"""Comprehensive unit and integration tests for Phase 5.2 Leakage-Safe Forecasting Framework."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.baselines import (  # noqa: E402
    DayOfWeekMedianBaseline,
    ExpandingMeanBaseline,
    ExpandingMedianBaseline,
    LastObservationBaseline,
    SeasonalNaiveLag7Baseline,
)
from src.forecasting.dataset_builder import (  # noqa: E402
    build_dataset_manifest,
    build_forecasting_dataset_from_frames,
    main,
)
from src.forecasting.feature_engineering import (  # noqa: E402
    ORIGIN_FEATURE_COLUMNS,
    TARGET_CALENDAR_COLUMNS,
    build_origin_features,
)
from src.forecasting.metrics import (  # noqa: E402
    compute_regression_metrics,
    evaluate_predictions_by_group,
    summarize_per_geography_errors,
)
from src.forecasting.split_generator import (  # noqa: E402
    assign_origin_and_target_splits,
    get_expanding_training_mask,
    get_test_eval_mask,
    get_validation_eval_mask,
    summarize_chronological_splits,
)
from src.features.feature_store import build_feature_store  # noqa: E402


def _make_panel_df(start: str, end: str, values_by_date: dict[str, float], geo: str = "G1") -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    vals = [values_by_date.get(d.strftime("%Y-%m-%d"), np.nan) for d in dates]
    return pd.DataFrame(
        {
            "geography_level": "district",
            "geography_id": geo,
            "target_name": "total_bio",
            "forecast_origin_date": dates,
            "obs_at_origin": vals,
        }
    )


def test_origin_features_no_future_leakage_and_missing_preservation() -> None:
    """Mutating future values (> t) must NEVER alter any lag or rolling feature at or before t."""
    base_vals = {
        "2025-09-01": 100.0,
        "2025-09-02": 0.0,  # genuine observed zero
        # Sep 03 intentionally missing (NaN)
        "2025-09-04": 40.0,
        "2025-09-08": 80.0,
        "2025-09-10": 200.0,
        "2025-09-11": 500.0,  # future relative to Sep 08
    }
    mutated_vals = dict(base_vals)
    mutated_vals["2025-09-09"] = 999999.0
    mutated_vals["2025-09-10"] = 888888.0
    mutated_vals["2025-09-11"] = 777777.0

    f1 = build_origin_features(_make_panel_df("2025-09-01", "2025-09-12", base_vals))
    f2 = build_origin_features(_make_panel_df("2025-09-01", "2025-09-12", mutated_vals))

    cutoff = pd.Timestamp("2025-09-08")
    pd.testing.assert_frame_equal(
        f1[f1["forecast_origin_date"] <= cutoff].reset_index(drop=True),
        f2[f2["forecast_origin_date"] <= cutoff].reset_index(drop=True),
    )

    # Verify exact hand-calculated values at origin 2025-09-08 (window [Sep 02 .. Sep 08]: {0, NaN, 40, NaN, NaN, NaN, 80})
    row8 = f1[f1["forecast_origin_date"] == pd.Timestamp("2025-09-08")].iloc[0]
    assert row8["hist_at_t"] == pytest.approx(80.0)
    assert np.isnan(row8["hist_at_t_minus_1"])  # Sep 07 missing -> NOT zero-filled!
    assert row8["hist_at_t_minus_7"] == pytest.approx(100.0)  # Sep 01
    assert row8["trailing_7d_obs_count"] == pytest.approx(3.0)  # {0, 40, 80}
    assert row8["trailing_7d_mean"] == pytest.approx(40.0)  # (0 + 40 + 80) / 3
    assert row8["trailing_7d_median"] == pytest.approx(40.0)
    assert row8["trailing_7d_std"] == pytest.approx(40.0)  # std([0, 40, 80], ddof=1) == 40.0
    assert row8["trailing_14d_obs_count"] == pytest.approx(4.0)  # includes Sep 01 (100.0)
    assert row8["trailing_14d_mean"] == pytest.approx(55.0)  # (100 + 0 + 40 + 80) / 4

    # Verify Sep 03 missing date preserves NaN in hist_at_t, zero on Sep 02 stays 0.0, and persistence tracks Sep 02 = 0.0
    row3 = f1[f1["forecast_origin_date"] == pd.Timestamp("2025-09-03")].iloc[0]
    assert np.isnan(row3["hist_at_t"])
    assert row3["last_obs_value"] == pytest.approx(0.0)
    assert row3["days_since_last_obs"] == pytest.approx(1.0)


def test_history_eligibility_cohort_filter_and_splits() -> None:
    """Verify per-origin 14-obs gate, district cohort thresholds, h=1/h=7 mappings, and expanding cutoffs."""
    # Construct 1 national, 1 state, and 2 districts (D_good passes 80/60/60; D_poor has only 18 days)
    all_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    # Drop 5 days in Sep so total union/bio/demo = 117 >= 80, keep genuine 0 on 2025-11-12, leave 2025-11-30 unobserved
    good_dates = [d for d in all_dates if d not in {pd.Timestamp("2025-09-05"), pd.Timestamp("2025-11-30")}]
    # For testing the 14/30d per-origin threshold: drop Sep 1..16 (so first 13 days observed only from Sep 17..Sep 29 -> 13 days; 14th on Sep 30)
    sparse_start_dates = [d for d in good_dates if d >= pd.Timestamp("2025-09-17")]

    nat_df = pd.DataFrame(
        {
            "date": sparse_start_dates,
            "total_bio": [0.0 if d == pd.Timestamp("2025-11-12") else 100.0 + i for i, d in enumerate(sparse_start_dates)],
            "total_demo": [200.0 + i for i, _ in enumerate(sparse_start_dates)],
            "biometric_observed": True,
            "demographic_observed": True,
        }
    )
    st_df = nat_df.assign(state="StateX")
    d_good = nat_df.assign(state="StateX", district="D_good")
    d_poor = nat_df.iloc[:18].copy().assign(state="StateX", district="D_poor")
    dist_df = pd.concat([d_good, d_poor], ignore_index=True)
    all_dists = pd.DataFrame({"state": ["StateX", "StateX"], "district": ["D_good", "D_poor"]})

    ds, cohort = build_forecasting_dataset_from_frames(
        national_df=nat_df,
        state_df=st_df,
        district_df=dist_df,
        all_districts_df=all_dists,
        targets=("total_bio", "total_demo"),
        horizons=(1, 7),
        grains=("national", "state", "district"),
    )

    # Cohort filter must exclude D_poor and retain D_good
    d_coh = cohort[cohort["geography_level"] == "district"].set_index("geography_id")
    assert bool(d_coh.loc["StateX | D_good", "cohort_eligible"]) is True
    assert bool(d_coh.loc["StateX | D_poor", "cohort_eligible"]) is False
    assert "insufficient" in str(d_coh.loc["StateX | D_poor", "cohort_tier"])
    assert "StateX | D_poor" not in set(ds["geography_id"])

    # Per-origin 14-obs gate: Sep 17..Sep 29 gives at most 13 obs in [t-29, t]; Sep 30 hits 14!
    nat_bio_h1 = ds[(ds["geography_level"] == "national") & (ds["target_name"] == "total_bio") & (ds["forecast_horizon"] == 1)]
    sep29 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-09-29")].iloc[0]
    sep30 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-09-30")].iloc[0]
    assert bool(sep29["eligible_origin"]) is False and sep29["trailing_30d_obs_count"] == 13.0
    assert bool(sep30["eligible_origin"]) is True and sep30["trailing_30d_obs_count"] == 14.0

    # Genuine 0 target on 2025-11-12 vs unobserved target on 2025-11-30
    nov11 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-11-11")].iloc[0]
    nov29 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-11-29")].iloc[0]
    assert bool(nov11["target_observed"]) is True and nov11["target_value"] == pytest.approx(0.0)
    assert bool(nov29["target_observed"]) is False and np.isnan(nov29["target_value"])

    # Out of study range on Dec 31 (h=1 -> Jan 01) and Dec 25..31 (h=7)
    dec31_h1 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-12-31")].iloc[0]
    assert dec31_h1["target_date"] == pd.Timestamp("2026-01-01")
    assert bool(dec31_h1["target_in_study_range"]) is False
    assert dec31_h1["target_window"] == "out_of_study_range"
    assert bool(dec31_h1["target_observed"]) is False

    # Horizon 7 feature parity & expanding cutoff leakage prevention
    nat_bio_h7 = ds[(ds["geography_level"] == "national") & (ds["target_name"] == "total_bio") & (ds["forecast_horizon"] == 7)]
    nov09_h7 = nat_bio_h7[nat_bio_h7["forecast_origin_date"] == pd.Timestamp("2025-11-09")].iloc[0]
    nov09_h1 = nat_bio_h1[nat_bio_h1["forecast_origin_date"] == pd.Timestamp("2025-11-09")].iloc[0]
    assert nov09_h7["target_date"] == pd.Timestamp("2025-11-16")
    assert bool(nov09_h7["is_cross_boundary_target"]) is True
    # Origin features at Nov 09 MUST be identical for h=1 and h=7 (neither uses t+1..t+6!)
    for col in ORIGIN_FEATURE_COLUMNS:
        v1, v7 = nov09_h1[col], nov09_h7[col]
        assert (pd.isna(v1) and pd.isna(v7)) or v1 == v7

    # Expanding-window training mask at eval_origin=2025-11-15 must block Nov 09 h=7 (target Nov 16 > Nov 15)
    # and must block all test targets Dec 01+!
    m_nov15 = get_expanding_training_mask(nat_bio_h7, eval_origin_date="2025-11-15")
    train_at_nov15 = nat_bio_h7[m_nov15]
    assert (train_at_nov15["target_date"] <= pd.Timestamp("2025-11-15")).all()
    assert pd.Timestamp("2025-11-09") not in set(train_at_nov15["forecast_origin_date"])

    m_dec01 = get_expanding_training_mask(nat_bio_h7, eval_origin_date="2025-12-01")
    train_at_dec01 = nat_bio_h7[m_dec01]
    assert (train_at_dec01["target_date"] <= pd.Timestamp("2025-12-01")).all()
    assert not (train_at_dec01["target_date"] > pd.Timestamp("2025-12-01")).any()

    # --- Phase 5.2.1 Horizon-Aware Validation Purging Checks ---
    # 1) h=1 validation origins remain untouched (Nov 10..Nov 29, target Nov 11..Nov 30 < Dec 01)
    val_h1_elig = nat_bio_h1[nat_bio_h1["origin_split"] == "validation"]
    assert not val_h1_elig["validation_purged_dec_overlap"].any()
    val_h1_eval = nat_bio_h1[get_validation_eval_mask(nat_bio_h1)]
    assert (val_h1_eval["target_date"] < pd.Timestamp("2025-12-01")).all()

    # 2) h=7 candidate validation origins Nov 24..29 target Dec 01..06 -> MUST be purged!
    val_h7_all = nat_bio_h7[nat_bio_h7["origin_split"] == "validation"]
    purged_h7 = val_h7_all[val_h7_all["validation_purged_dec_overlap"]]
    assert len(purged_h7) == 6
    assert set(purged_h7["forecast_origin_date"]) == set(pd.date_range("2025-11-24", "2025-11-29", freq="D"))
    assert set(purged_h7["target_date"]) == set(pd.date_range("2025-12-01", "2025-12-06", freq="D"))
    assert (purged_h7["effective_split"] == "validation_purged_dec_overlap").all()

    # 3) Strict non-overlap between validation eval targets and test eval targets
    val_h7_eval = nat_bio_h7[get_validation_eval_mask(nat_bio_h7)]
    test_h7_eval = nat_bio_h7[get_test_eval_mask(nat_bio_h7)]
    assert not val_h7_eval.empty and not test_h7_eval.empty
    assert val_h7_eval["target_date"].max() < pd.Timestamp("2025-12-01")
    assert test_h7_eval["target_date"].min() >= pd.Timestamp("2025-12-01")
    assert set(val_h7_eval["target_date"]).isdisjoint(set(test_h7_eval["target_date"]))
    assert val_h7_eval["target_observed"].all() and test_h7_eval["target_observed"].all()

    # 4) Verify training cutoff invariance at EVERY validation and test origin
    for eval_dt in pd.date_range("2025-11-10", "2025-12-31", freq="D"):
        tr_sub = nat_bio_h7[get_expanding_training_mask(nat_bio_h7, eval_origin_date=eval_dt)]
        assert (tr_sub["target_date"] <= eval_dt).all()
        assert tr_sub["target_observed"].all()

    # 5) Unobserved targets (Nov 30) and out-of-range test targets (> Dec 31) excluded from eval masks & metrics
    assert pd.Timestamp("2025-11-30") not in set(val_h7_eval["target_date"])
    assert pd.Timestamp("2026-01-01") not in set(nat_bio_h1[get_test_eval_mask(nat_bio_h1)]["target_date"])
    m_missing = compute_regression_metrics(val_h7_all["target_value"], np.zeros(len(val_h7_all)))
    assert m_missing["scorable_targets"] == int(val_h7_all["target_observed"].sum())


def test_baselines_interface_and_seasonal_naive_lag7_strictness() -> None:
    """Verify baseline strict origin cutoffs, missing-anchor non-substitution, and DOW matching."""
    idx = pd.to_datetime(
        [
            "2025-11-03",  # Mon
            "2025-11-04",  # Tue
            # Nov 05 (Wed) missing!
            "2025-11-10",  # Mon
            "2025-11-11",  # Tue (origin)
            "2025-11-12",  # Wed (FUTURE relative to Nov 11 -> must NEVER be read!)
            "2025-11-18",  # Tue (FUTURE relative to Nov 11!)
        ]
    )
    hist = pd.Series([10.0, 20.0, 30.0, 40.0, 99999.0, 88888.0], index=idx)

    # Predicting from origin 2025-11-11:
    # h=1 -> target 2025-11-12 (Wed), anchor = 2025-11-05 (Wed, MISSING -> must NOT fall back!)
    sn = SeasonalNaiveLag7Baseline()
    p_h1 = sn.predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA")
    assert np.isnan(p_h1.y_pred)
    assert p_h1.status == "missing_lag_7_anchor"

    # h=7 -> target 2025-11-18 (Tue), anchor = 2025-11-11 (Tue, OBSERVED = 40.0)
    p_h7 = sn.predict_one(hist, "2025-11-11", 7, "total_bio", "ALL_INDIA")
    assert p_h7.y_pred == pytest.approx(40.0)
    assert p_h7.status == "ok"

    # Persistence ignores future Nov 12/18 entries
    lo = LastObservationBaseline().predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA")
    assert lo.y_pred == pytest.approx(40.0)

    # Expanding mean / median only over Nov 03, 04, 10, 11 -> [10, 20, 30, 40]
    em = ExpandingMeanBaseline().predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA")
    emd = ExpandingMedianBaseline().predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA")
    assert em.y_pred == pytest.approx(25.0) and em.n_obs_used == 4
    assert emd.y_pred == pytest.approx(25.0)

    # Insufficient history status check
    assert ExpandingMeanBaseline(min_obs=10).predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA").status == "insufficient_history_lt_10"

    # DOW median for target 2025-11-18 (Tue) uses Tue [20, 40] -> 30.0 (excludes Nov 18 future)
    dow = DayOfWeekMedianBaseline().predict_one(hist, "2025-11-11", 7, "total_bio", "ALL_INDIA")
    assert dow.y_pred == pytest.approx(30.0) and dow.n_obs_used == 2
    assert DayOfWeekMedianBaseline(min_same_dow_obs=2).predict_one(hist, "2025-11-11", 1, "total_bio", "ALL_INDIA").status == "insufficient_same_weekday_history_lt_2"


def test_metrics_wape_zero_denominator_and_grouped_summaries() -> None:
    """Verify exact MAE, RMSE, WAPE, zero-denominator guard, and per-geography error breakout."""
    y_true = [100.0, 200.0, np.nan]
    y_pred = [110.0, 180.0, 999.0]
    m = compute_regression_metrics(y_true, y_pred, eligible_origins=3)
    assert m["eligible_origins"] == 3
    assert m["scorable_targets"] == 2
    assert m["scored_forecasts"] == 2
    assert m["forecast_coverage_rate_pct"] == pytest.approx(2 / 3 * 100.0)
    assert m["mae"] == pytest.approx(15.0)  # (10 + 20) / 2
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))
    assert m["wape"] == pytest.approx(30.0 / 300.0 * 100.0)
    assert m["wape_status"] == "ok"

    mz = compute_regression_metrics([0.0, 0.0], [1.0, 2.0])
    assert np.isnan(mz["wape"]) and mz["wape_status"] == "zero_denominator"

    df_eval = pd.DataFrame(
        {
            "target_name": ["total_bio"] * 4,
            "forecast_horizon": [1] * 4,
            "geography_level": ["district"] * 4,
            "geography_id": ["D1", "D1", "D2", "D2"],
            "origin_split": ["test"] * 4,
            "eligible_origin": [True] * 4,
            "target_value": [10.0, 20.0, 100.0, 200.0],
            "y_pred": [12.0, 22.0, 90.0, 190.0],
        }
    )
    g_sum = evaluate_predictions_by_group(df_eval)
    per_geo = summarize_per_geography_errors(df_eval)
    assert len(g_sum) == 1 and len(per_geo) == 2
    assert per_geo.set_index("geography_id").loc["D1", "mae"] == pytest.approx(2.0)
    assert per_geo.set_index("geography_id").loc["D2", "mae"] == pytest.approx(10.0)


def test_phase5_2_cli_determinism_and_real_workspace_outputs(tmp_path: Path) -> None:
    """Verify deterministic CLI execution on synthetic Phase 3 store and validate real Phase 5.2 deliverables."""
    processed_dir = tmp_path / "data" / "processed"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_dates = list(pd.date_range("2025-09-01", "2025-12-31", freq="D"))
    bio_rows, demo_rows, enrol_rows = [], [], []
    for i, dt in enumerate(all_dates):
        bio_rows.append((dt, "StateA", "Dist1", "110001", 50 + i, 50, "StateA", "Dist1", "b.csv", False, False))
        demo_rows.append((dt, "StateA", "Dist1", "110001", 30, 70 + i, "StateA", "Dist1", "d.csv", False, False))
        enrol_rows.append((dt, "StateA", "Dist1", "110001", 5, 2, 0, "StateA", "Dist1", "e.csv", False, False))

    pd.DataFrame(bio_rows, columns=["date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]).to_parquet(processed_dir / "biometric_clean.parquet", index=False)
    pd.DataFrame(demo_rows, columns=["date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17_", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]).to_parquet(processed_dir / "demographic_clean.parquet", index=False)
    pd.DataFrame(enrol_rows, columns=["date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18_greater", "state_raw", "district_raw", "source_file", "is_extreme_value", "pincode_multi_state_flag"]).to_parquet(processed_dir / "enrolment_clean.parquet", index=False)

    build_feature_store(processed_dir=processed_dir, reports_dir=reports_dir, chunk_size=500)
    out_dir = processed_dir / "forecasting"
    p5_rep = reports_dir / "phase5"

    assert main(["--processed-dir", str(processed_dir), "--reports-dir", str(p5_rep)]) == 0
    m1 = pd.read_csv(out_dir / "forecast_dataset_manifest.csv")
    e1 = pd.read_csv(out_dir / "forecast_eligibility_summary.csv")
    s1 = pd.read_csv(out_dir / "forecast_split_summary.csv")

    assert main(["--processed-dir", str(processed_dir), "--reports-dir", str(p5_rep)]) == 0
    pd.testing.assert_frame_equal(m1, pd.read_csv(out_dir / "forecast_dataset_manifest.csv"))
    pd.testing.assert_frame_equal(e1, pd.read_csv(out_dir / "forecast_eligibility_summary.csv"))
    pd.testing.assert_frame_equal(s1, pd.read_csv(out_dir / "forecast_split_summary.csv"))

    # Real workspace integration validation when Phase 5.2 outputs exist
    real_out = PROJECT_ROOT / "data" / "processed" / "forecasting"
    real_rep = PROJECT_ROOT / "reports" / "phase5"
    if not (real_out / "forecast_dataset_manifest.csv").is_file():
        pytest.skip("Real Phase 5.2 outputs not generated yet")

    real_man = pd.read_csv(real_out / "forecast_dataset_manifest.csv")
    assert len(real_man) == 2 * 2 * 3  # 2 targets x 2 horizons x 3 grains
    real_elig = pd.read_csv(real_out / "forecast_eligibility_summary.csv")
    d_elig = real_elig[real_elig["geography_level"] == "district"]
    assert len(d_elig) == 807
    assert int(d_elig["cohort_eligible"].sum()) == 759

    real_splits = pd.read_csv(real_out / "forecast_split_summary.csv")
    assert {"train_initial", "validation", "boundary_gap", "test"}.issubset(set(real_splits["origin_split"]))
    h1_val = real_splits[(real_splits["forecast_horizon"] == 1) & (real_splits["origin_split"] == "validation")]
    assert (h1_val["purged_validation_dec_overlap_rows"] == 0).all()
    assert (h1_val["max_target_date"] <= "2025-11-30").all()
    h7_val = real_splits[(real_splits["forecast_horizon"] == 7) & (real_splits["origin_split"] == "validation")]
    assert (h7_val["purged_validation_dec_overlap_rows"] > 0).all()
    assert (h7_val["purged_origin_range"] == "2025-11-24..2025-11-29").all()
    assert (h7_val["purged_target_range"] == "2025-12-01..2025-12-06").all()
    assert (h7_val["max_target_date"] <= "2025-11-30").all()

    for md in (
        "phase5_2_forecasting_framework.md",
        "phase5_2_leakage_prevention_report.md",
        "phase5_2_chronological_split_report.md",
        "phase5_2_1_horizon_boundary_audit.md",
    ):
        assert (real_rep / md).is_file()


def test_phase5_2_2_evaluation_mask_split_isolation() -> None:
    """Comprehensive Phase 5.2.2 regression tests (Subsections A-E) for strict split isolation."""
    # Construct complete Sep 1 - Dec 31 panel with deliberate missing date (Nov 30), observed zero (Nov 15, Dec 10),
    # and all split segments across both h=1 and h=7.
    dates = [
        d
        for d in pd.date_range("2025-09-01", "2025-12-31", freq="D")
        if d != pd.Timestamp("2025-11-30")
    ]
    bio_vals = [
        0.0 if d in {pd.Timestamp("2025-11-15"), pd.Timestamp("2025-12-10")} else 100.0 + i
        for i, d in enumerate(dates)
    ]
    nat_df = pd.DataFrame(
        {
            "date": dates,
            "total_bio": bio_vals,
            "total_demo": [200.0 + i for i, _ in enumerate(dates)],
            "biometric_observed": True,
            "demographic_observed": True,
        }
    )
    st_df = nat_df.assign(state="StateA")
    dist_df = nat_df.assign(state="StateA", district="DistA")
    all_dists = pd.DataFrame({"state": ["StateA"], "district": ["DistA"]})

    ds, _ = build_forecasting_dataset_from_frames(
        national_df=nat_df,
        state_df=st_df,
        district_df=dist_df,
        all_districts_df=all_dists,
        targets=("total_bio",),
        horizons=(1, 7),
        grains=("national",),
    )

    val_mask = get_validation_eval_mask(ds)
    test_mask = get_test_eval_mask(ds)
    val_rows = ds[val_mask]
    test_rows = ds[test_mask]

    # --- A. Validation isolation ---
    assert not val_rows.empty
    assert (val_rows["effective_split"] == "validation").all()
    assert not (val_rows["origin_split"] == "train_initial").any()
    assert not val_rows["validation_purged_dec_overlap"].any()
    assert (val_rows["target_date"] < pd.Timestamp("2025-12-01")).all()

    # --- B. Test isolation ---
    assert not test_rows.empty
    assert (test_rows["effective_split"] == "test").all()
    assert not (test_rows["origin_split"] == "train_initial").any()
    assert not (test_rows["origin_split"] == "validation").any()
    assert not test_rows["validation_purged_dec_overlap"].any()
    assert set(val_rows.index).isdisjoint(set(test_rows.index))

    # --- C. Horizon-specific boundaries ---
    v_h1 = val_rows[val_rows["forecast_horizon"] == 1]
    assert v_h1["forecast_origin_date"].min() == pd.Timestamp("2025-11-10")
    assert v_h1["forecast_origin_date"].max() == pd.Timestamp("2025-11-28")  # Nov 29 targets unobserved Nov 30
    assert (ds[(ds["forecast_horizon"] == 1) & (ds["origin_split"] == "validation")]["forecast_origin_date"].min() == pd.Timestamp("2025-11-10"))
    assert (ds[(ds["forecast_horizon"] == 1) & (ds["origin_split"] == "validation")]["forecast_origin_date"].max() == pd.Timestamp("2025-11-29"))

    v_h7 = val_rows[val_rows["forecast_horizon"] == 7]
    assert v_h7["forecast_origin_date"].min() == pd.Timestamp("2025-11-10")
    assert v_h7["forecast_origin_date"].max() == pd.Timestamp("2025-11-22")  # Nov 23 targets unobserved Nov 30
    purged_h7 = ds[(ds["forecast_horizon"] == 7) & (ds["effective_split"] == "validation_purged_dec_overlap")]
    assert set(purged_h7["forecast_origin_date"]) == set(pd.date_range("2025-11-24", "2025-11-29", freq="D"))
    assert (test_rows["target_date"] >= pd.Timestamp("2025-12-01")).all()
    assert (test_rows["target_date"] <= pd.Timestamp("2025-12-31")).all()

    # Defense-in-depth: even if effective_split is explicitly mutated or missing on pre-labeled frame,
    # get_validation_eval_mask & get_test_eval_mask enforce strict effective_split membership!
    tampered = ds.copy()
    tampered.loc[val_rows.index[0], "effective_split"] = "validation_purged_dec_overlap"
    tampered.loc[test_rows.index[0], "effective_split"] = "validation_purged_dec_overlap"
    assert val_rows.index[0] not in ds[get_validation_eval_mask(tampered)].index
    assert test_rows.index[0] not in ds[get_test_eval_mask(tampered)].index

    # --- D. Expanding training cutoff across every evaluation origin ---
    for h in (1, 7):
        sub_h = ds[ds["forecast_horizon"] == h]
        for eval_dt in pd.date_range("2025-11-10", "2025-12-31", freq="D"):
            tr = sub_h[get_expanding_training_mask(sub_h, eval_origin_date=eval_dt)]
            assert tr["target_observed"].all()
            assert tr["eligible_origin"].all()
            assert (tr["target_date"] <= eval_dt).all()
            assert not (tr["target_date"] > eval_dt).any()

    # --- E. Missing, genuine zero, and out-of-range targets ---
    # Genuine zeros on Nov 15 (val) and Dec 10 (test) MUST remain eligible/valid
    assert pd.Timestamp("2025-11-15") in set(val_rows["target_date"])
    assert val_rows[val_rows["target_date"] == pd.Timestamp("2025-11-15")]["target_value"].iloc[0] == pytest.approx(0.0)
    assert pd.Timestamp("2025-12-10") in set(test_rows["target_date"])
    assert test_rows[test_rows["target_date"] == pd.Timestamp("2025-12-10")]["target_value"].iloc[0] == pytest.approx(0.0)
    # Missing Nov 30 and out-of-range > Dec 31 MUST remain excluded
    assert pd.Timestamp("2025-11-30") not in set(val_rows["target_date"])
    assert not (~test_rows["target_in_study_range"]).any()
