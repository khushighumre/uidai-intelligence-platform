from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting.dataset_builder import build_forecasting_dataset_from_frames
from src.forecasting.ml_features import (
    ML_ALL_PREDICTOR_COLUMNS,
    ML_CATEGORICAL_PREDICTOR_COLUMNS,
    ML_NUMERIC_PREDICTOR_COLUMNS,
    build_ml_feature_dataframe,
    extract_parent_state,
    load_ml_config,
    split_ml_features_target_meta,
    validate_feature_origin_safety,
    validate_no_forbidden_columns,
)


def _make_synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic multi-state, multi-district frames over Sep-Dec 2025 with gaps & genuine zeros."""
    all_dates = pd.date_range("2025-09-01", "2025-12-31", freq="D")
    # Include gaps before & around Nov 15 so missing lags and valid zeros can both be tested
    gap_dates = {
        pd.Timestamp("2025-10-12"),
        pd.Timestamp("2025-11-08"),
        pd.Timestamp("2025-11-15"),
        pd.Timestamp("2025-11-30"),
        pd.Timestamp("2025-12-14"),
    }
    obs_dates = [d for d in all_dates if d not in gap_dates]

    def _vals(dates: list[pd.Timestamp], base: float, zero_day: pd.Timestamp | None = None) -> tuple[list[float], list[float]]:
        bio, demo = [], []
        for idx, d in enumerate(dates):
            if zero_day is not None and d == zero_day:
                bio.append(0.0)
                demo.append(0.0)
            else:
                bio.append(float(base + (idx % 7) * 15.0))
                demo.append(float(base * 1.2 + ((idx + 3) % 7) * 10.0))
        return bio, demo

    b1, d1 = _vals(obs_dates, base=100.0, zero_day=pd.Timestamp("2025-11-14"))
    b2, d2 = _vals(obs_dates, base=220.0)

    # Homonymous district "Aurangabad" across two states to test parent_state isolation
    dist_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": obs_dates,
                    "state": "Bihar",
                    "district": "Aurangabad",
                    "total_bio": b1,
                    "total_demo": d1,
                    "biometric_observed": True,
                    "demographic_observed": True,
                }
            ),
            pd.DataFrame(
                {
                    "date": obs_dates,
                    "state": "Maharashtra",
                    "district": "Aurangabad",
                    "total_bio": b2,
                    "total_demo": d2,
                    "biometric_observed": True,
                    "demographic_observed": True,
                }
            ),
        ],
        ignore_index=True,
    )
    state_df = (
        dist_df.groupby(["date", "state"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    nat_df = (
        dist_df.groupby(["date"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    all_dists = pd.DataFrame(
        {"state": ["Bihar", "Maharashtra"], "district": ["Aurangabad", "Aurangabad"]}
    )
    return nat_df, state_df, dist_df, all_dists


# ---------------------------------------------------------------------------
# 1 & 2. Future mutation and h=7 intermediate-window isolation (t+1..t+6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_name", ["total_bio", "total_demo"])
@pytest.mark.parametrize("horizon", [1, 7])
@pytest.mark.parametrize("geography_level", ["district", "state"])
def test_future_mutation_and_h7_isolation(target_name: str, horizon: int, geography_level: str) -> None:
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds1, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    feat1 = build_ml_feature_dataframe(ds1, target_name=target_name, horizon=horizon, geography_level=geography_level)

    cutoff = pd.Timestamp("2025-11-16")
    # Mutate all observations strictly after cutoff t (including t+1..t+6 and December)
    dist_mut = dist_df.copy()
    future_mask = pd.to_datetime(dist_mut["date"]) > cutoff
    dist_mut.loc[future_mask, "total_bio"] = 999999.0
    dist_mut.loc[future_mask, "total_demo"] = 888888.0
    st_mut = (
        dist_mut.groupby(["date", "state"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    nat_mut = (
        dist_mut.groupby(["date"], as_index=False)[["total_bio", "total_demo"]]
        .sum()
        .assign(biometric_observed=True, demographic_observed=True)
    )
    ds2, _ = build_forecasting_dataset_from_frames(nat_mut, st_mut, dist_mut, all_dists)
    feat2 = build_ml_feature_dataframe(ds2, target_name=target_name, horizon=horizon, geography_level=geography_level)

    f1_le = feat1[feat1["forecast_origin_date"] <= cutoff].reset_index(drop=True)
    f2_le = feat2[feat2["forecast_origin_date"] <= cutoff].reset_index(drop=True)

    X1, _, _ = split_ml_features_target_meta(f1_le)
    X2, _, _ = split_ml_features_target_meta(f2_le)
    pd.testing.assert_frame_equal(X1, X2)

    # Specifically verify h=7 at origin 2025-11-16 did NOT absorb mutated t+1..t+6 values (999999 / 888888)
    X1_at_cutoff = X1[f1_le["forecast_origin_date"] == cutoff]
    for col in ML_NUMERIC_PREDICTOR_COLUMNS:
        assert (X1_at_cutoff[col].dropna() < 100000.0).all()


# ---------------------------------------------------------------------------
# 3. Missingness vs genuine zero preservation
# ---------------------------------------------------------------------------


def test_missingness_remains_distinct_from_genuine_zero() -> None:
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    feat = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="district")
    X, y, meta = split_ml_features_target_meta(feat)

    # Origin 2025-11-14 in Bihar | Aurangabad has genuine observed zero (0.0)
    zero_idx = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["forecast_origin_date"] == pd.Timestamp("2025-11-14"))
    assert float(X.loc[zero_idx, "hist_at_t"].iloc[0]) == pytest.approx(0.0)
    assert int(X.loc[zero_idx, "hist_at_t_is_observed"].iloc[0]) == 1
    assert float(X.loc[zero_idx, "last_obs_value"].iloc[0]) == pytest.approx(0.0)
    assert float(X.loc[zero_idx, "days_since_last_obs"].iloc[0]) == pytest.approx(0.0)

    # Origin 2025-11-15 is a reporting gap (unobserved) -> NaN hist_at_t, flag=0, lag-7 anchor Nov 8 also gap -> flag=0
    gap_idx = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["forecast_origin_date"] == pd.Timestamp("2025-11-15"))
    assert np.isnan(X.loc[gap_idx, "hist_at_t"].iloc[0])
    assert int(X.loc[gap_idx, "hist_at_t_is_observed"].iloc[0]) == 0
    assert np.isnan(X.loc[gap_idx, "hist_at_t_minus_7"].iloc[0])
    assert int(X.loc[gap_idx, "hist_at_t_minus_7_is_observed"].iloc[0]) == 0
    assert float(X.loc[gap_idx, "days_since_last_obs"].iloc[0]) == pytest.approx(1.0)
    assert float(X.loc[gap_idx, "last_obs_value"].iloc[0]) == pytest.approx(0.0)

    # Target y: Nov 13 origin targeting Nov 14 (genuine zero) vs Nov 14 origin targeting Nov 15 (missing NaN)
    t_zero = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["target_date"] == pd.Timestamp("2025-11-14"))
    t_miss = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["target_date"] == pd.Timestamp("2025-11-15"))
    assert bool(meta.loc[t_zero, "target_observed"].iloc[0]) is True
    assert float(y.loc[t_zero].iloc[0]) == pytest.approx(0.0)
    assert bool(meta.loc[t_miss, "target_observed"].iloc[0]) is False
    assert np.isnan(y.loc[t_miss].iloc[0])

    # Derived ratio formula check on 2025-11-16
    row_16 = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["forecast_origin_date"] == pd.Timestamp("2025-11-16"))
    m7 = float(X.loc[row_16, "trailing_7d_mean"].iloc[0])
    m14 = float(X.loc[row_16, "trailing_14d_mean"].iloc[0])
    assert float(X.loc[row_16, "trailing_7d_vs_14d_ratio"].iloc[0]) == pytest.approx(m7 / (m14 + 1.0), rel=1e-5)

    # Calendar month-end/month-start checks
    t_nov30 = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["target_date"] == pd.Timestamp("2025-11-30"))
    t_dec01 = (meta["geography_id"] == "Bihar | Aurangabad") & (meta["target_date"] == pd.Timestamp("2025-12-01"))
    assert int(X.loc[t_nov30, "target_day_of_month"].iloc[0]) == 30
    assert int(X.loc[t_nov30, "target_is_month_end"].iloc[0]) == 1
    assert int(X.loc[t_dec01, "target_day_of_month"].iloc[0]) == 1
    assert int(X.loc[t_dec01, "target_is_month_start"].iloc[0]) == 1


# ---------------------------------------------------------------------------
# 4. Forbidden columns and Phase 5.4.1 YAML alignment
# ---------------------------------------------------------------------------


def test_forbidden_columns_excluded_and_yaml_aligned() -> None:
    cfg = load_ml_config()
    assert cfg["ml_models_trained_in_5_4_1"] is False

    for bad_col in (
        "target_value",
        "target_observed",
        "origin_month",
        "target_month",
        "effective_split",
        "total_bio_lag_1",
        "total_bio_rolling_mean_7",
        "district_reporting_days",
        "bio_daily_mean",
        "active_pincodes",
        "total_operations",
    ):
        assert bad_col not in ML_ALL_PREDICTOR_COLUMNS
        with pytest.raises(ValueError):
            validate_no_forbidden_columns([*ML_ALL_PREDICTOR_COLUMNS, bad_col])

    # Confirm validator catches inconsistent NaN vs flag
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)
    feat = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="district")
    corrupt = feat.copy()
    na_row = corrupt["hist_at_t"].isna().idxmax()
    corrupt.loc[na_row, "hist_at_t_is_observed"] = 1
    with pytest.raises(ValueError, match="hist_at_t_is_observed"):
        validate_feature_origin_safety(corrupt)


# ---------------------------------------------------------------------------
# 5. Geographic safety & invalid input failure
# ---------------------------------------------------------------------------


def test_geographic_parent_state_safety_and_invalid_inputs() -> None:
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)

    d_feat = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=7, geography_level="district")
    assert set(d_feat["parent_state"].unique()) == {"Bihar", "Maharashtra"}
    assert set(d_feat["geography_id"].unique()) == {"Bihar | Aurangabad", "Maharashtra | Aurangabad"}

    s_feat = build_ml_feature_dataframe(ds, target_name="total_demo", horizon=7, geography_level="state")
    assert (s_feat["parent_state"] == s_feat["geography_id"]).all()

    # Malformed district geography_id without ' | ' must fail explicitly
    with pytest.raises(ValueError, match="Malformed district geography_id"):
        extract_parent_state(pd.Series(["Aurangabad"]), pd.Series(["district"]))

    # Unsupported grain / target / horizon fail clearly
    with pytest.raises(ValueError):
        build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="national")
    with pytest.raises(ValueError):
        build_ml_feature_dataframe(ds, target_name="total_enroll", horizon=1, geography_level="district")
    with pytest.raises(ValueError):
        build_ml_feature_dataframe(ds, target_name="total_bio", horizon=14, geography_level="district")

    # Tampered horizon alignment must fail
    tampered = ds.copy()
    m = (tampered["target_name"] == "total_bio") & (tampered["forecast_horizon"] == 7) & (tampered["geography_level"] == "district")
    tampered.loc[m, "target_date"] = tampered.loc[m, "target_date"] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="Horizon alignment check failed"):
        build_ml_feature_dataframe(tampered, target_name="total_bio", horizon=7, geography_level="district")


# ---------------------------------------------------------------------------
# 6 & 7. Determinism and schema integrity
# ---------------------------------------------------------------------------


def test_determinism_and_schema_integrity() -> None:
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)

    f_ordered = build_ml_feature_dataframe(ds, target_name="total_demo", horizon=7, geography_level="district")
    ds_shuffled = ds.sample(frac=1.0, random_state=42).reset_index(drop=True)
    f_shuffled = build_ml_feature_dataframe(ds_shuffled, target_name="total_demo", horizon=7, geography_level="district")

    X1, y1, m1 = split_ml_features_target_meta(f_ordered)
    X2, y2, m2 = split_ml_features_target_meta(f_shuffled)

    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)
    pd.testing.assert_frame_equal(m1, m2)

    assert tuple(X1.columns) == ML_ALL_PREDICTOR_COLUMNS
    assert len(ML_ALL_PREDICTOR_COLUMNS) == len(ML_NUMERIC_PREDICTOR_COLUMNS) + len(ML_CATEGORICAL_PREDICTOR_COLUMNS)
    for col in ("geography_level", "geography_id", "forecast_origin_date", "target_date", "forecast_horizon", "target_name", "target_observed"):
        assert col in m1.columns


# ---------------------------------------------------------------------------
# Phase 5.4.2 Batch 1.1: Defensive Hardening Tests
# ---------------------------------------------------------------------------


def test_duplicate_composite_identity_rejection_and_legitimate_keys() -> None:
    from src.forecasting.ml_features import validate_unique_identities

    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)

    # 1) Valid multi-target, multi-horizon, multi-grain frame has zero duplicates (even when shuffled)
    validate_unique_identities(ds)
    validate_unique_identities(ds.sample(frac=1.0, random_state=7))

    # Same geography & origin with different target_name (bio vs demo) or horizon (1 vs 7) remain valid
    pair = ds[
        (ds["geography_level"] == "district")
        & (ds["geography_id"] == "Bihar | Aurangabad")
        & (ds["forecast_origin_date"] == pd.Timestamp("2025-11-10"))
    ]
    assert len(pair) == 4  # 2 targets x 2 horizons
    validate_unique_identities(pair)

    # 2) Exact duplicate composite identity must raise ValueError identifying condition & duplicate count
    dup_row = ds[
        (ds["geography_level"] == "district")
        & (ds["target_name"] == "total_bio")
        & (ds["forecast_horizon"] == 1)
    ].iloc[[0]]
    ds_with_dup = pd.concat([ds, dup_row], ignore_index=True)

    with pytest.raises(ValueError, match=r"Duplicate composite identity detected.*2 rows across 1 duplicate keys"):
        build_ml_feature_dataframe(ds_with_dup, target_name="total_bio", horizon=1, geography_level="district")


@pytest.mark.parametrize("bad_inf", [np.inf, -np.inf])
def test_numerical_finiteness_rejects_infinity_preserves_nan(bad_inf: float) -> None:
    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)

    # Baseline valid slice preserves legitimate predictor NaNs without raising
    feat_ok = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="district")
    assert feat_ok["hist_at_t"].isna().any()

    # Positive or negative infinity in predictor must raise ValueError
    ds_pred_inf = ds.copy()
    mask = (
        (ds_pred_inf["target_name"] == "total_bio")
        & (ds_pred_inf["forecast_horizon"] == 1)
        & (ds_pred_inf["geography_level"] == "district")
    )
    first_idx = ds_pred_inf[mask].index[0]
    ds_pred_inf.loc[first_idx, "trailing_7d_mean"] = bad_inf
    with pytest.raises(ValueError, match="infinity"):
        build_ml_feature_dataframe(ds_pred_inf, target_name="total_bio", horizon=1, geography_level="district")

    # Positive or negative infinity in observed target_value must raise ValueError
    ds_targ_inf = ds.copy()
    obs_idx = ds_targ_inf[mask & ds_targ_inf["target_observed"]].index[0]
    ds_targ_inf["target_value"] = ds_targ_inf["target_value"].astype(np.float64)
    ds_targ_inf.loc[obs_idx, "target_value"] = bad_inf
    with pytest.raises(ValueError, match="infinity"):
        build_ml_feature_dataframe(ds_targ_inf, target_name="total_bio", horizon=1, geography_level="district")


def test_target_integrity_hardening_all_error_cases() -> None:
    from src.forecasting.ml_features import validate_target_integrity

    nat_df, st_df, dist_df, all_dists = _make_synthetic_frames()
    ds, _ = build_forecasting_dataset_from_frames(nat_df, st_df, dist_df, all_dists)

    # Valid case: contains positive observed, genuine zero observed, and unobserved NaN targets
    feat_ok = build_ml_feature_dataframe(ds, target_name="total_bio", horizon=1, geography_level="district")
    assert ((feat_ok["target_observed"]) & (feat_ok["target_value"] > 0)).any()
    assert ((feat_ok["target_observed"]) & (feat_ok["target_value"] == 0)).any()
    assert ((~feat_ok["target_observed"]) & (feat_ok["target_value"].isna())).any()
    validate_target_integrity(feat_ok)

    # 1) Null target_observed
    df_null_obs = feat_ok.copy()
    df_null_obs["target_observed"] = df_null_obs["target_observed"].astype(object)
    df_null_obs.iloc[0, df_null_obs.columns.get_loc("target_observed")] = None
    with pytest.raises(ValueError, match="null/missing"):
        validate_target_integrity(df_null_obs)

    # 2) Invalid target_observed type/values (int and string)
    df_int_obs = feat_ok.copy()
    df_int_obs["target_observed"] = df_int_obs["target_observed"].astype(int)
    with pytest.raises(ValueError, match="valid boolean values only"):
        validate_target_integrity(df_int_obs)

    df_str_obs = feat_ok.copy()
    df_str_obs["target_observed"] = df_str_obs["target_observed"].astype(str)
    with pytest.raises(ValueError, match="valid boolean values only"):
        validate_target_integrity(df_str_obs)

    # 3) Negative observed target
    df_neg = feat_ok.copy()
    obs_pos = df_neg[df_neg["target_observed"]].index[0]
    df_neg.loc[obs_pos, "target_value"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        validate_target_integrity(df_neg)

    # 4) Missing (NaN) observed target
    df_miss_obs = feat_ok.copy()
    df_miss_obs.loc[obs_pos, "target_value"] = np.nan
    with pytest.raises(ValueError, match="target_observed==True with NaN target_value"):
        validate_target_integrity(df_miss_obs)

    # 5) Non-missing unobserved target
    df_nonna_unobs = feat_ok.copy()
    unobs_pos = df_nonna_unobs[~df_nonna_unobs["target_observed"]].index[0]
    df_nonna_unobs.loc[unobs_pos, "target_value"] = 0.0
    with pytest.raises(ValueError, match="target_observed==False.*non-NaN"):
        validate_target_integrity(df_nonna_unobs)


def test_composite_identity_horizon_validation_rejects_fractional_null_nonnumeric_and_inf() -> None:
    from src.forecasting.ml_features import validate_unique_identities

    base = pd.DataFrame(
        {
            "geography_level": ["district", "district"],
            "geography_id": ["Bihar | Aurangabad", "Bihar | Aurangabad"],
            "target_name": ["total_bio", "total_bio"],
            "forecast_horizon": [1, 7],
            "forecast_origin_date": [pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-10")],
        }
    )

    # Valid integer horizons (and exact integer float like 1.0 vs 7.0) pass cleanly
    validate_unique_identities(base)
    valid_float_int = base.copy()
    valid_float_int["forecast_horizon"] = [1.0, 7.0]
    validate_unique_identities(valid_float_int)

    # Duplicate across 1 vs 1.0 must still be caught as duplicate identity
    dup_mixed = base.copy()
    dup_mixed["forecast_horizon"] = [1, 1.0]
    with pytest.raises(ValueError, match="Duplicate composite identity detected"):
        validate_unique_identities(dup_mixed)

    # Fractional horizon (e.g., 1.5) must be rejected rather than silently truncated to 1
    frac_df = base.copy()
    frac_df["forecast_horizon"] = [1.5, 7.0]
    with pytest.raises(ValueError, match="fractional values detected"):
        validate_unique_identities(frac_df)

    # Null horizon
    null_df = base.copy()
    null_df["forecast_horizon"] = [None, 7]
    with pytest.raises(ValueError, match="null/missing values detected"):
        validate_unique_identities(null_df)

    # Positive infinity
    pos_inf_df = base.copy()
    pos_inf_df["forecast_horizon"] = [np.inf, 7.0]
    with pytest.raises(ValueError, match=r"\+inf=1"):
        validate_unique_identities(pos_inf_df)

    # Negative infinity
    neg_inf_df = base.copy()
    neg_inf_df["forecast_horizon"] = [1.0, -np.inf]
    with pytest.raises(ValueError, match=r"-inf=1"):
        validate_unique_identities(neg_inf_df)

    # Non-numeric string & boolean horizons
    str_df = base.copy()
    str_df["forecast_horizon"] = ["one", "7"]
    with pytest.raises(ValueError, match="non-numeric values detected"):
        validate_unique_identities(str_df)

    bool_df = base.copy()
    bool_df["forecast_horizon"] = [True, False]
    with pytest.raises(ValueError, match="boolean values"):
        validate_unique_identities(bool_df)


def test_composite_identity_horizon_int64_range_boundaries() -> None:
    from src.forecasting.ml_features import validate_unique_identities

    base = pd.DataFrame(
        {
            "geography_level": ["district", "district"],
            "geography_id": ["Bihar | Aurangabad", "Bihar | Aurangabad"],
            "target_name": ["total_bio", "total_bio"],
            "forecast_horizon": [1, 7],
            "forecast_origin_date": [pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-10")],
        }
    )

    # Exact int64 min and max bounds as integers must pass cleanly
    exact_bounds = base.copy()
    exact_bounds["forecast_horizon"] = pd.Series(
        [np.iinfo(np.int64).min, np.iinfo(np.int64).max], dtype=np.int64
    )
    validate_unique_identities(exact_bounds)

    # Positive out-of-range via float64 (1e25 and 2**63 == 9223372036854775808.0)
    for bad_pos in (1e25, float(2**63)):
        pos_oob = base.copy()
        pos_oob["forecast_horizon"] = [bad_pos, 7.0]
        with pytest.raises(ValueError, match="np.int64 range"):
            validate_unique_identities(pos_oob)

    # Positive out-of-range via Python int / object and uint64
    pos_py_oob = base.copy()
    pos_py_oob["forecast_horizon"] = pd.Series([2**63, 7], dtype=object)
    with pytest.raises(ValueError, match="np.int64 range"):
        validate_unique_identities(pos_py_oob)

    pos_u64_oob = base.copy()
    pos_u64_oob["forecast_horizon"] = pd.Series([2**63, 7], dtype=np.uint64)
    with pytest.raises(ValueError, match="np.int64 range"):
        validate_unique_identities(pos_u64_oob)

    # Negative out-of-range via float64 (-1e25) and Python int (-2**63 - 1)
    neg_oob = base.copy()
    neg_oob["forecast_horizon"] = [-1e25, 7.0]
    with pytest.raises(ValueError, match="np.int64 range"):
        validate_unique_identities(neg_oob)

    neg_py_oob = base.copy()
    neg_py_oob["forecast_horizon"] = pd.Series([-(2**63) - 1, 7], dtype=object)
    with pytest.raises(ValueError, match="np.int64 range"):
        validate_unique_identities(neg_py_oob)


def test_composite_identity_horizon_nullable_uint64_extension_dtype() -> None:
    from src.forecasting.ml_features import validate_unique_identities

    base = pd.DataFrame(
        {
            "geography_level": ["district", "district"],
            "geography_id": ["Bihar | Aurangabad", "Bihar | Aurangabad"],
            "target_name": ["total_bio", "total_bio"],
            "forecast_horizon": [1, 7],
            "forecast_origin_date": [pd.Timestamp("2025-11-10"), pd.Timestamp("2025-11-10")],
        }
    )

    # Valid nullable UInt64 values within int64 range
    u64_valid = base.copy()
    u64_valid["forecast_horizon"] = pd.Series([1, 7], dtype="UInt64")
    validate_unique_identities(u64_valid)

    # Exact int64 max inside nullable UInt64 must pass without float precision loss
    u64_exact_max = base.copy()
    u64_exact_max["forecast_horizon"] = pd.Series([np.iinfo(np.int64).max, 7], dtype="UInt64")
    validate_unique_identities(u64_exact_max)

    # Out-of-range value inside nullable UInt64 must raise ValueError before casting
    u64_oob = base.copy()
    u64_oob["forecast_horizon"] = pd.Series([2**63, 7], dtype="UInt64")
    with pytest.raises(ValueError, match="np.int64 range"):
        validate_unique_identities(u64_oob)
