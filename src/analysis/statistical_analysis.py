"""Statistical correlation and hypothesis testing with dependence awareness and FDR control."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .analysis_utils import benjamini_hochberg, safe_correlation


def _rank_biserial_from_u(u_stat: float, n1: int, n2: int) -> float:
    """Compute rank-biserial correlation r = (2*U)/(n1*n2) - 1 in [-1, 1]."""
    if n1 == 0 or n2 == 0:
        return np.nan
    return float((2.0 * u_stat) / (n1 * n2) - 1.0)


def _kruskal_epsilon_squared(h_stat: float, n_total: int, k_groups: int) -> float:
    if n_total <= k_groups:
        return np.nan
    return float(max(0.0, (h_stat - k_groups + 1.0) / (n_total - k_groups)))


def _cramers_v(chi2_stat: float, n_total: int, n_rows: int, n_cols: int) -> float:
    denom = n_total * min(n_rows - 1, n_cols - 1)
    if denom <= 0:
        return np.nan
    return float(np.sqrt(chi2_stat / denom))


def moving_block_bootstrap_weekday_diff(
    calendar_series: pd.Series,
    is_weekend: pd.Series,
    block_length: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Time-series moving-block bootstrap for median(weekday) - median(weekend).

    Accounts for serial autocorrelation across consecutive days without assuming i.i.d. daily draws.
    """
    vals = pd.to_numeric(calendar_series, errors="coerce").to_numpy(dtype=np.float64)
    wknd = is_weekend.to_numpy(dtype=bool)
    n_cal = len(vals)

    s = pd.Series(vals)
    valid_l1 = s.notna() & s.shift(1).notna()
    acf1 = float(np.corrcoef(s[valid_l1], s.shift(1)[valid_l1])[0, 1]) if valid_l1.sum() > 2 else 0.0
    n_obs = int(np.sum(~np.isnan(vals)))
    n_eff = float(n_obs * (1.0 - max(0.0, acf1)) / (1.0 + max(0.0, acf1))) if n_obs > 0 else 0.0

    wd_obs = vals[~wknd & ~np.isnan(vals)]
    we_obs = vals[wknd & ~np.isnan(vals)]
    empty_result = {
        "n_obs": n_obs,
        "n_weekday": int(wd_obs.size),
        "n_weekend": int(we_obs.size),
        "acf_lag1": acf1,
        "n_eff": n_eff,
        "med_weekday": np.nan,
        "med_weekend": np.nan,
        "med_diff": np.nan,
        "boot_mean": np.nan,
        "boot_median": np.nan,
        "boot_bias": np.nan,
        "boot_std": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "sym_ci_low": np.nan,
        "sym_ci_high": np.nan,
        "basic_obs_ci_low": np.nan,
        "basic_obs_ci_high": np.nan,
        "perc_ci_low": np.nan,
        "perc_ci_high": np.nan,
        "p_value": np.nan,
        "p_value_eq": np.nan,
        "p_value_sym": np.nan,
        "centering_method": "mean_centered_equal_tailed_e_eq_b_minus_mean_b",
    }
    if wd_obs.size == 0 or we_obs.size == 0 or n_cal < block_length:
        return empty_result

    med_wd = float(np.median(wd_obs))
    med_we = float(np.median(we_obs))
    obs_diff = med_wd - med_we

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_cal / block_length))
    starts = np.arange(0, n_cal - block_length + 1)

    boot_diffs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(st, st + block_length) for st in chosen])[:n_cal]
        bv = vals[idx]
        bw = wknd[idx]
        v_wd = bv[~bw & ~np.isnan(bv)]
        v_we = bv[bw & ~np.isnan(bv)]
        if v_wd.size > 0 and v_we.size > 0:
            boot_diffs.append(float(np.median(v_wd) - np.median(v_we)))

    if not boot_diffs:
        return empty_result

    b_arr = np.asarray(boot_diffs, dtype=np.float64)
    boot_mean = float(np.mean(b_arr))
    boot_median = float(np.median(b_arr))
    boot_bias = float(boot_mean - obs_diff)
    boot_std = float(np.std(b_arr, ddof=1)) if b_arr.size > 1 else 0.0

    perc_low, perc_high = (float(x) for x in np.percentile(b_arr, [2.5, 97.5]))
    # Approach A (obs-diff centered error: e_obs* = b* - obs_diff)
    basic_obs_ci_low = float(2.0 * obs_diff - perc_high)
    basic_obs_ci_high = float(2.0 * obs_diff - perc_low)

    # Approach B (mean-centered error: e_mean* = b* - mean(b*)):
    # Report matching pairs cleanly so primary p-value and CI share the exact same construction:
    # 1) Equal-tailed primary: CI_eq = [obs_diff - Q97.5(e), obs_diff - Q2.5(e)] paired with p_eq.
    # 2) Symmetric-tail reference: CI_sym = [obs_diff - Q95(|e|), obs_diff + Q95(|e|)] paired with p_sym.
    err_mean = b_arr - boot_mean
    q_err_low, q_err_high = (float(x) for x in np.percentile(err_mean, [2.5, 97.5]))
    ci_low = float(obs_diff - q_err_high)
    ci_high = float(obs_diff - q_err_low)
    p_upper = float((np.sum(err_mean >= obs_diff) + 1.0) / (len(err_mean) + 1.0))
    p_lower = float((np.sum(err_mean <= obs_diff) + 1.0) / (len(err_mean) + 1.0))
    p_eq = float(min(1.0, 2.0 * min(p_upper, p_lower)))

    q_abs95 = float(np.percentile(np.abs(err_mean), 95.0))
    sym_ci_low = float(obs_diff - q_abs95)
    sym_ci_high = float(obs_diff + q_abs95)
    p_sym = float((np.sum(np.abs(err_mean) >= abs(obs_diff)) + 1.0) / (len(err_mean) + 1.0))

    return {
        "n_obs": n_obs,
        "n_weekday": int(wd_obs.size),
        "n_weekend": int(we_obs.size),
        "acf_lag1": acf1,
        "n_eff": n_eff,
        "med_weekday": med_wd,
        "med_weekend": med_we,
        "med_diff": obs_diff,
        "boot_mean": boot_mean,
        "boot_median": boot_median,
        "boot_bias": boot_bias,
        "boot_std": boot_std,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "sym_ci_low": sym_ci_low,
        "sym_ci_high": sym_ci_high,
        "basic_obs_ci_low": basic_obs_ci_low,
        "basic_obs_ci_high": basic_obs_ci_high,
        "perc_ci_low": perc_low,
        "perc_ci_high": perc_high,
        "p_value": p_eq,
        "p_value_eq": p_eq,
        "p_value_sym": p_sym,
        "centering_method": "mean_centered_equal_tailed_e_eq_b_minus_mean_b",
    }


def build_calendar_scaffold(
    national_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Build an explicit daily calendar scaffold [start_date, end_date] preserving unobserved days as NaN."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    sub = national_df[(national_df["date"] >= start_ts) & (national_df["date"] <= end_ts)].copy()
    cal = pd.DataFrame({"date": pd.date_range(start_ts, end_ts, freq="D")}).merge(sub, on="date", how="left")
    cal["is_weekend"] = cal["date"].dt.dayofweek >= 5
    return cal


def run_december_exclusion_sensitivity(
    national_df: pd.DataFrame,
    start_date: str = "2025-09-01",
    end_date: str = "2025-11-30",
    block_length: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Sensitivity analysis on the explicit 91-day Sep 1-Nov 30 scaffold (preserving Nov 30 as NaN if unobserved)."""
    nat = national_df.copy()
    nat["date"] = pd.to_datetime(nat["date"])
    cal = build_calendar_scaffold(nat, start_date, end_date)
    rows: list[dict[str, Any]] = []
    for metric in ("total_bio", "total_demo", "total_enroll", "total_operations"):
        b_res = moving_block_bootstrap_weekday_diff(
            cal[metric], cal["is_weekend"], block_length=block_length, n_boot=n_boot, seed=seed
        )
        rows.append(
            {
                "metric": metric,
                "calendar_days": int(len(cal)),
                "n_obs": b_res["n_obs"],
                "n_weekday": b_res["n_weekday"],
                "n_weekend": b_res["n_weekend"],
                "obs_diff": b_res["med_diff"],
                "boot_mean": b_res["boot_mean"],
                "boot_std": b_res["boot_std"],
                "ci_eq_low": b_res["ci_low"],
                "ci_eq_high": b_res["ci_high"],
                "p_eq": b_res["p_value_eq"],
                "ci_sym_low": b_res["sym_ci_low"],
                "ci_sym_high": b_res["sym_ci_high"],
                "p_sym": b_res["p_value_sym"],
                "perc_ci_low": b_res["perc_ci_low"],
                "perc_ci_high": b_res["perc_ci_high"],
            }
        )
    sens_df = pd.DataFrame(rows)
    sens_df["fdr_p_eq_family4"] = benjamini_hochberg(sens_df["p_eq"].to_numpy(dtype=np.float64))
    sens_df["fdr_p_sym_family4"] = benjamini_hochberg(sens_df["p_sym"].to_numpy(dtype=np.float64))
    return sens_df


def run_correlation_analysis(
    national_df: pd.DataFrame,
    state_summary_df: pd.DataFrame,
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute between-district, within-district (state-clustered & date-demeaned), state, and national correlations."""
    rows: list[dict[str, Any]] = []

    def _add_pair(
        family: str,
        scope: str,
        var_x: str,
        var_y: str,
        x: pd.Series,
        y: pd.Series,
        missing_policy: str,
        limitation: str,
    ) -> None:
        for method in ("spearman", "pearson"):
            res = safe_correlation(x, y, method=method)
            rows.append(
                {
                    "family_name": family,
                    "analysis_scope": scope,
                    "inference_status": "exploratory_serial_autocorrelation" if "national_daily" in scope else "cross_sectional_descriptive_association",
                    "variable_x": var_x,
                    "variable_y": var_y,
                    "method": method,
                    "sample_size": res["n"],
                    "correlation": res["r"],
                    "ci_95_low": res["ci_low"],
                    "ci_95_high": res["ci_high"],
                    "raw_p_value": res["p_value"],
                    "missing_data_handling": missing_policy,
                    "limitation": limitation,
                }
            )

    # Family 1: Between-district associations (1 summary row per district)
    cov_20 = district_summary_df[
        (district_summary_df["biometric_observed_days"] >= 20)
        & (district_summary_df["demographic_observed_days"] >= 20)
        & (district_summary_df["enrolment_observed_days"] >= 20)
    ].copy()

    between_specs = [
        ("total_bio_sum", "total_demo_sum", district_summary_df, "all_districts_pairwise_complete"),
        ("total_bio_sum", "total_enroll_sum", district_summary_df, "all_districts_pairwise_complete"),
        ("total_demo_sum", "total_enroll_sum", district_summary_df, "all_districts_pairwise_complete"),
        ("bio_daily_mean", "demo_daily_mean", cov_20, "districts_with_ge_20_obs_days_all_sources"),
        ("bio_daily_mean", "enroll_daily_mean", cov_20, "districts_with_ge_20_obs_days_all_sources"),
        ("demo_daily_mean", "enroll_daily_mean", cov_20, "districts_with_ge_20_obs_days_all_sources"),
        ("total_operations_sum", "active_pincodes", district_summary_df, "all_districts_pairwise_complete"),
        ("total_bio_sum", "active_pincodes", district_summary_df, "all_districts_pairwise_complete"),
        ("total_demo_sum", "active_pincodes", district_summary_df, "all_districts_pairwise_complete"),
        ("total_enroll_sum", "active_pincodes", district_summary_df, "all_districts_pairwise_complete"),
        ("total_operations_sum", "active_reporting_days", district_summary_df, "all_districts_pairwise_complete"),
    ]
    for vx, vy, df_src, scope_lbl in between_specs:
        _add_pair(
            family="between_district_correlations",
            scope=f"between_district_{scope_lbl}",
            var_x=vx,
            var_y=vy,
            x=df_src[vx],
            y=df_src[vy],
            missing_policy="Pairwise complete cases; unobserved sources excluded (never zero-filled)",
            limitation="Cross-sectional district association; confounded by district population/size (no population denominator) and non-causal.",
        )

    # Family 2: Within-district temporal associations (Sep-Dec >=20 days)
    # Report BOTH unadjusted median/IQR across districts AND date-demeaned log-residual median/IQR,
    # using state-level clustering (median per state -> Wilcoxon across k states) instead of treating
    # ~775 spatially/temporally coupled districts as independent observations.
    dense_dist = district_daily_df[district_daily_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    within_specs = [
        ("total_bio", "total_demo"),
        ("total_bio", "total_enroll"),
        ("total_demo", "total_enroll"),
        ("total_operations", "active_pincodes"),
    ]
    for vx, vy in within_specs:
        sub_pair = dense_dist[["date", "state", "district", vx, vy]].copy()
        sub_pair[vx] = pd.to_numeric(sub_pair[vx], errors="coerce").astype(np.float64)
        sub_pair[vy] = pd.to_numeric(sub_pair[vy], errors="coerce").astype(np.float64)
        sub_pair = sub_pair.dropna()

        # Date-demeaned log(1+x) residuals remove shared national calendar shocks
        sub_pair["_lx"] = np.log1p(sub_pair[vx])
        sub_pair["_ly"] = np.log1p(sub_pair[vy])
        sub_pair["_rx"] = sub_pair["_lx"] - sub_pair.groupby("date")["_lx"].transform("mean")
        sub_pair["_ry"] = sub_pair["_ly"] - sub_pair.groupby("date")["_ly"].transform("mean")

        for method in ("spearman", "pearson"):
            dist_records: list[tuple[str, float]] = []
            for (st, _), grp in sub_pair.groupby(["state", "district"], sort=False):
                if len(grp) < 20:
                    continue
                res = safe_correlation(grp[vx], grp[vy], method=method)
                if not np.isnan(res["r"]):
                    dist_records.append((st, res["r"]))

            n_dists = len(dist_records)
            if n_dists >= 3:
                rdf = pd.DataFrame(dist_records, columns=["state", "r"])
                med_r = float(rdf["r"].median())
                q25, q75 = (float(x) for x in rdf["r"].quantile([0.25, 0.75]))
                st_meds = rdf.groupby("state")["r"].median().to_numpy(dtype=np.float64)
                if st_meds.size >= 3 and np.any(st_meds != 0):
                    _, p_val = stats.wilcoxon(st_meds)
                    p_val_f = float(p_val)
                else:
                    p_val_f = np.nan
            else:
                med_r, q25, q75, p_val_f, st_meds = np.nan, np.nan, np.nan, np.nan, np.array([])

            rows.append(
                {
                    "family_name": "within_district_temporal_correlations",
                    "analysis_scope": "within_district_sep_dec_ge20_days_state_clustered",
                    "inference_status": "exploratory_cross_state_dependence_remains",
                    "variable_x": vx,
                    "variable_y": vy,
                    "method": f"{method}_median_across_districts",
                    "sample_size": n_dists,
                    "correlation": med_r,
                    "ci_95_low": q25,
                    "ci_95_high": q75,
                    "raw_p_value": p_val_f,
                    "missing_data_handling": f"Per-district Sep-Dec paired days (n={n_dists} districts); CI=Q25-Q75 IQR; exploratory state-clustered Wilcoxon across {len(st_meds)} states",
                    "limitation": "Exploratory p-value only: states exhibit strong daily co-movement (median cross-state log1p bio r=0.966) and unequal district counts (1-75); median/IQR remain descriptive.",
                }
            )

        # Date-demeaned log-residual within-district correlation (removes national calendar factor)
        resid_records: list[tuple[str, float]] = []
        for (st, _), grp in sub_pair.groupby(["state", "district"], sort=False):
            if len(grp) < 20:
                continue
            res = safe_correlation(grp["_rx"], grp["_ry"], method="pearson")
            if not np.isnan(res["r"]):
                resid_records.append((st, res["r"]))
        n_res_dists = len(resid_records)
        if n_res_dists >= 3:
            res_df = pd.DataFrame(resid_records, columns=["state", "r"])
            med_res = float(res_df["r"].median())
            q25_res, q75_res = (float(x) for x in res_df["r"].quantile([0.25, 0.75]))
            st_res = res_df.groupby("state")["r"].median().to_numpy(dtype=np.float64)
            p_res = float(stats.wilcoxon(st_res)[1]) if (st_res.size >= 3 and np.any(st_res != 0)) else np.nan
        else:
            med_res, q25_res, q75_res, p_res, st_res = np.nan, np.nan, np.nan, np.nan, np.array([])

        rows.append(
            {
                "family_name": "within_district_temporal_correlations",
                "analysis_scope": "within_district_sep_dec_date_demeaned_log_state_clustered",
                "inference_status": "exploratory_cross_state_dependence_remains",
                "variable_x": vx,
                "variable_y": vy,
                "method": "date_demeaned_log_pearson_median",
                "sample_size": n_res_dists,
                "correlation": med_res,
                "ci_95_low": q25_res,
                "ci_95_high": q75_res,
                "raw_p_value": p_res,
                "missing_data_handling": f"Date-demeaned log(1+x) within districts (n={n_res_dists} districts); CI=IQR; exploratory state-clustered Wilcoxon across {len(st_res)} states",
                "limitation": "Removes national daily calendar shocks, but regional/administrative dependence across states cannot be ruled out; p-value is exploratory and median/IQR are descriptive.",
            }
        )

    # Family 3: State-level & National-daily correlations
    dense_nat = national_df[national_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    for vx, vy in (("total_bio", "total_demo"), ("total_bio", "total_enroll"), ("total_demo", "total_enroll"), ("total_operations", "active_pincodes")):
        _add_pair(
            family="state_and_national_correlations",
            scope="national_daily_sep_dec",
            var_x=vx,
            var_y=vy,
            x=dense_nat[vx],
            y=dense_nat[vy],
            missing_policy="Observed Sep-Dec national reporting dates only",
            limitation="Serial autocorrelation and shared reporting-day coverage inflate daily p-values; descriptive only.",
        )

    for vx, vy in (("total_bio", "total_demo"), ("total_bio", "total_enroll"), ("total_demo", "total_enroll")):
        _add_pair(
            family="state_and_national_correlations",
            scope="between_state_totals",
            var_x=vx,
            var_y=vy,
            x=state_summary_df[vx],
            y=state_summary_df[vy],
            missing_policy="All canonical states/UTs",
            limitation="Driven strongly by state population/geographic scale (no population denominator available).",
        )

    corr_df = pd.DataFrame(rows)
    corr_df["family_size"] = corr_df.groupby("family_name")["raw_p_value"].transform("count")
    corr_df["fdr_adjusted_p_value"] = np.nan
    for _, idx in corr_df.groupby("family_name").groups.items():
        corr_df.loc[idx, "fdr_adjusted_p_value"] = benjamini_hochberg(
            corr_df.loc[idx, "raw_p_value"].to_numpy(dtype=np.float64)
        )
    corr_df["significant_fdr_0_05"] = corr_df["fdr_adjusted_p_value"] < 0.05
    return corr_df


def run_hypothesis_tests(
    national_df: pd.DataFrame,
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Execute statistically defensible hypothesis tests with dependence awareness and BH FDR control."""
    tests: list[dict[str, Any]] = []

    # --- Descriptive Regime Diagnostics (Mar-Jul batch snapshots vs Sep-Dec daily exports) ---
    # Explicitly excluded from formal inferential FDR families because reporting cadence differs fundamentally.
    nat = national_df.copy()
    nat["is_dense"] = nat["date"] >= pd.Timestamp("2025-09-01")
    for metric, obs_col in (
        ("total_bio", "biometric_observed"),
        ("total_demo", "demographic_observed"),
        ("total_enroll", "enrolment_observed"),
        ("total_operations", None),
    ):
        sub = nat[nat[obs_col]] if obs_col else nat
        g_dense = pd.to_numeric(sub.loc[sub["is_dense"], metric], errors="coerce").dropna()
        g_sparse = pd.to_numeric(sub.loc[~sub["is_dense"], metric], errors="coerce").dropna()
        tests.append(
            {
                "test_id": f"regime_comparison_dense_vs_sparse_{metric}",
                "family_name": "descriptive_reporting_regime_only",
                "audit_status": "descriptive_only_incomparable_regimes",
                "research_question": f"How do exported {metric} observation magnitudes compare between Sep-Dec daily exports and Mar-Jul batch snapshots?",
                "null_hypothesis": "Descriptive reporting-regime comparison only (not an inferential test of real operational demand).",
                "alternative_hypothesis": "N/A (reporting cadences are incomparable: monthly batch snapshots vs daily records).",
                "sample_definition": f"National observed dates: Sep-Dec daily n={len(g_dense)}, Mar-Jul batch snapshots n={len(g_sparse)}",
                "test_method": "Descriptive median comparison (superseded naive Mann-Whitney U)",
                "justification": "Mar-Jul contains 1 snapshot date/month in bio/demo; treating snapshot totals as daily demand commits reporting-cadence confounding.",
                "statistic": np.nan,
                "raw_p_value": np.nan,
                "effect_size_metric": "median_ratio_dense_to_sparse",
                "effect_size": float(g_dense.median() / g_sparse.median()) if (len(g_dense) and len(g_sparse) and g_sparse.median() > 0) else np.nan,
                "interpretation": f"Sep-Dec daily median={g_dense.median():,.1f} vs Mar-Jul snapshot median={g_sparse.median():,.1f}" if len(g_dense) and len(g_sparse) else "Insufficient data",
                "limitations": "Differences reflect batch-aggregation vs daily-export format, not changes in underlying Aadhaar demand.",
            }
        )

    # --- Family 1: Time-Series-Aware Weekday vs Weekend (7-Day Moving-Block Bootstrap on Sep-Dec Calendar) ---
    dense_nat = nat[nat["is_dense"]].copy()
    cal_sep_dec = build_calendar_scaffold(dense_nat, pd.Timestamp("2025-09-01"), dense_nat["date"].max())

    for metric in ("total_bio", "total_demo", "total_enroll", "total_operations"):
        b_res = moving_block_bootstrap_weekday_diff(
            cal_sep_dec[metric], cal_sep_dec["is_weekend"], block_length=7, n_boot=2000, seed=42
        )
        tests.append(
            {
                "test_id": f"sep_dec_weekday_vs_weekend_{metric}",
                "family_name": "temporal_weekday_block_bootstrap",
                "audit_status": "active_inferential_block_bootstrap",
                "research_question": f"Within Sep-Dec 2025, does median national daily {metric} differ between weekdays and weekends after accounting for serial autocorrelation?",
                "null_hypothesis": f"Mean-centered 7-day block error e*=b*-mean(b*) around 0 yields equal-tailed two-sided null for median(weekday) - median(weekend) of {metric}.",
                "alternative_hypothesis": f"Median(weekday) - median(weekend) for {metric} differs from 0.",
                "sample_definition": f"Sep-Dec {len(cal_sep_dec)}-day calendar (n_obs={b_res['n_obs']}, wkday={b_res['n_weekday']}, wkend={b_res['n_weekend']}, acf1={b_res['acf_lag1']:.3f}, n_eff={b_res['n_eff']:.1f})",
                "test_method": "Moving-Block Bootstrap (L=7 days, B=2000, seed=42; equal-tailed dual of mean-centered e*=b*-mean(b*))",
                "justification": "Daily totals exhibit positive lag-1 autocorrelation (acf1=0.21-0.60); 7-day blocks preserve weekly dependence, mean-centered equal-tailed p_eq and CI_eq share exact finite-sample duality under median skewness.",
                "statistic": b_res["med_diff"],
                "raw_p_value": b_res["p_value_eq"],
                "effect_size_metric": "median_diff_95pct_equal_tailed_mean_centered_ci",
                "effect_size": b_res["med_diff"],
                "interpretation": f"Weekday med={b_res['med_weekday']:,.1f} vs Weekend med={b_res['med_weekend']:,.1f}; equal-tailed 95% CI=[{b_res['ci_low']:,.1f}, {b_res['ci_high']:,.1f}] (p_eq={b_res['p_value_eq']:.4f}); symmetric 95% CI=[{b_res['sym_ci_low']:,.1f}, {b_res['sym_ci_high']:,.1f}] (p_sym={b_res['p_value_sym']:.4f}); obs-centered=[{b_res['basic_obs_ci_low']:,.1f}, {b_res['basic_obs_ci_high']:,.1f}]; perc=[{b_res['perc_ci_low']:,.1f}, {b_res['perc_ci_high']:,.1f}]" if not np.isnan(b_res["med_diff"]) else "Insufficient data",
                "limitations": "Sensitive to clustered Oct-Dec gaps (21 missing union days); corrected 91-day Sep 1-Nov 30 sensitivity yields total_demo obs_diff=+91,749.0 (raw p_eq=0.0430, BH m=4 p=0.1719, CI_eq=[+2,623.0, +167,462.6]). Mean-centering assumes stationary error shape.",
            }
        )

    # --- Family 2: Cross-State & District Group Comparisons ---
    dense_dist = district_daily_df[district_daily_df["date"] >= pd.Timestamp("2025-09-01")].copy()
    for col in ("total_bio", "total_demo", "total_enroll", "total_operations", "child_enrollment_share"):
        dense_dist[f"_{col}_f"] = pd.to_numeric(dense_dist[col], errors="coerce").astype(np.float64)

    dist_dense_agg = dense_dist.groupby(["state", "district"], as_index=False).agg(
        obs_days=("date", "nunique"),
        bio_days=("biometric_observed", "sum"),
        demo_days=("demographic_observed", "sum"),
        enroll_days=("enrolment_observed", "sum"),
        med_bio=("_total_bio_f", "median"),
        med_demo=("_total_demo_f", "median"),
        med_enroll=("_total_enroll_f", "median"),
        med_ops=("_total_operations_f", "median"),
        med_child_share=("_child_enrollment_share_f", "median"),
    )
    elig = dist_dense_agg[dist_dense_agg["obs_days"] >= 20].copy()
    state_sizes = elig["state"].value_counts()
    major_states = sorted(state_sizes[state_sizes >= 10].index.tolist())
    elig_major = elig[elig["state"].isin(major_states)]

    for metric_col, min_days_col, label in (
        ("med_bio", "bio_days", "median_daily_bio"),
        ("med_demo", "demo_days", "median_daily_demo"),
        ("med_enroll", "enroll_days", "median_daily_enroll"),
        ("med_ops", "obs_days", "median_daily_operations"),
        ("med_child_share", "enroll_days", "median_child_enrollment_share"),
    ):
        sub = elig_major[elig_major[min_days_col] >= 20].dropna(subset=[metric_col])
        groups = [grp[metric_col].to_numpy(dtype=np.float64) for _, grp in sub.groupby("state") if len(grp) >= 10]
        k = len(groups)
        n_tot = sum(len(g) for g in groups)
        if k >= 2 and np.unique(np.concatenate(groups)).size > 1:
            h_stat, p_val = stats.kruskal(*groups)
            eps2 = _kruskal_epsilon_squared(float(h_stat), n_tot, k)
        else:
            h_stat, p_val, eps2 = np.nan, np.nan, np.nan
        tests.append(
            {
                "test_id": f"kruskal_states_{label}",
                "family_name": "state_and_district_groups",
                "audit_status": "active_inferential",
                "research_question": f"Does district {label} during Sep-Dec 2025 differ across states with >=10 well-observed districts?",
                "null_hypothesis": f"District {label} distributions are equal across the compared states.",
                "alternative_hypothesis": f"At least one state differs in district {label} distribution.",
                "sample_definition": f"Districts with >=20 Sep-Dec observed days in states with >=10 such districts (k={k} states, n={n_tot} districts)",
                "test_method": "Kruskal-Wallis H",
                "justification": "Non-parametric rank test using 1 summary per district (avoids daily pseudo-replication).",
                "statistic": float(h_stat) if not np.isnan(h_stat) else np.nan,
                "raw_p_value": float(p_val) if not np.isnan(p_val) else np.nan,
                "effect_size_metric": "epsilon_squared",
                "effect_size": eps2,
                "interpretation": f"k={k} states compared; epsilon_squared={eps2:.4f}" if not np.isnan(eps2) else "Insufficient groups",
                "limitations": "Descriptive state differences reflect unadjusted population, district area, and centre counts.",
            }
        )

    has_multi = district_summary_df[district_summary_df["pincode_multi_state_count"] > 0]["total_operations_sum"].dropna()
    no_multi = district_summary_df[district_summary_df["pincode_multi_state_count"] == 0]["total_operations_sum"].dropna()
    if len(has_multi) >= 5 and len(no_multi) >= 5:
        u_stat, p_val = stats.mannwhitneyu(has_multi, no_multi, alternative="two-sided")
        eff = _rank_biserial_from_u(float(u_stat), len(has_multi), len(no_multi))
    else:
        u_stat, p_val, eff = np.nan, np.nan, np.nan
    tests.append(
        {
            "test_id": "multistate_pincode_vs_singlestate_districts_total_ops",
            "family_name": "state_and_district_groups",
            "audit_status": "active_inferential",
            "research_question": "Do districts containing multi-state pincodes differ in cumulative operations from single-state pincode districts?",
            "null_hypothesis": "Cumulative operational totals have identical distributions in multi-state vs single-state pincode districts.",
            "alternative_hypothesis": "Cumulative operational totals differ between the two district groups.",
            "sample_definition": f"Multi-state pincode districts n={len(has_multi)} vs Single-state districts n={len(no_multi)}",
            "test_method": "Mann-Whitney U (two-sided)",
            "justification": "Non-parametric comparison on district-level summaries (1 observation per district).",
            "statistic": float(u_stat) if not np.isnan(u_stat) else np.nan,
            "raw_p_value": float(p_val) if not np.isnan(p_val) else np.nan,
            "effect_size_metric": "rank_biserial_r",
            "effect_size": eff,
            "interpretation": f"Multi-state median={has_multi.median():,.1f} vs Single-state median={no_multi.median():,.1f}" if len(has_multi) and len(no_multi) else "Insufficient data",
            "limitations": "Confounded by state reorganization history (e.g., AP/Telangana districts).",
        }
    )

    # --- Descriptive Source-Coverage Summaries (Serially Dependent National Dates; Not Valid for i.i.d. Fisher's Exact) ---
    # Retained purely as descriptive proportions because national all_sources_observed exhibits lag-1 ACF ~0.80-0.81
    # and only 10-11 runs across 115 dates (vs ~56 expected under independence).
    nat_s_all = int(nat.loc[~nat["is_dense"], "all_sources_observed"].sum())
    nat_s_tot = int((~nat["is_dense"]).sum())
    nat_d_all = int(nat.loc[nat["is_dense"], "all_sources_observed"].sum())
    nat_d_tot = int(nat["is_dense"].sum())
    tests.append(
        {
            "test_id": "national_date_all_sources_observed_sparse_vs_dense",
            "family_name": "descriptive_source_coverage_only",
            "audit_status": "descriptive_only_serially_dependent_runs",
            "research_question": "What are the national-date 3-source completeness proportions in Mar-Jul vs Sep-Dec?",
            "null_hypothesis": "Descriptive coverage comparison only (Fisher's exact p-value retired due to acf1=0.815 and 11 runs).",
            "alternative_hypothesis": "N/A (clustered export regimes violate i.i.d. hypergeometric assumptions).",
            "sample_definition": f"National reporting dates (n={len(nat)}: Mar-Jul={nat_s_tot}, Sep-Dec={nat_d_tot})",
            "test_method": "Descriptive completeness proportion (superseded Fisher's exact test)",
            "justification": "National all_sources_observed has lag-1 ACF=0.815 and 11 runs (vs 55.8 expected i.i.d.); independence is violated.",
            "statistic": np.nan,
            "raw_p_value": np.nan,
            "effect_size_metric": "completeness_rate_diff",
            "effect_size": float((nat_d_all / nat_d_tot) - (nat_s_all / nat_s_tot)) if (nat_s_tot and nat_d_tot) else np.nan,
            "interpretation": f"Mar-Jul {nat_s_all}/{nat_s_tot} ({nat_s_all/nat_s_tot*100:.1f}%) vs Sep-Dec {nat_d_all}/{nat_d_tot} ({nat_d_all/nat_d_tot*100:.1f}%)",
            "limitations": "Reflects clustered export availability across months (e.g., Dec enrolment stops early) rather than independent daily draws.",
        }
    )

    wk_all = int(dense_nat.loc[~dense_nat["is_weekend"], "all_sources_observed"].sum())
    wk_tot = int((~dense_nat["is_weekend"]).sum())
    we_all = int(dense_nat.loc[dense_nat["is_weekend"], "all_sources_observed"].sum())
    we_tot = int(dense_nat["is_weekend"].sum())
    tests.append(
        {
            "test_id": "national_date_all_sources_observed_weekday_vs_weekend_dense",
            "family_name": "descriptive_source_coverage_only",
            "audit_status": "descriptive_only_serially_dependent_runs",
            "research_question": "What are the Sep-Dec national-date 3-source completeness proportions on weekdays vs weekends?",
            "null_hypothesis": "Descriptive coverage comparison only (Fisher's exact p-value retired due to acf1=0.801 and 10 runs).",
            "alternative_hypothesis": "N/A (serial persistence in missing source feeds violates i.i.d. assumptions).",
            "sample_definition": f"Sep-Dec national reporting dates (n={len(dense_nat)}: wkday={wk_tot}, wkend={we_tot})",
            "test_method": "Descriptive completeness proportion (superseded Fisher's exact test)",
            "justification": "Sep-Dec all_sources_observed has lag-1 ACF=0.801 and 10 runs (vs 46.7 expected i.i.d.); independence is violated.",
            "statistic": np.nan,
            "raw_p_value": np.nan,
            "effect_size_metric": "completeness_rate_diff",
            "effect_size": float((wk_all / wk_tot) - (we_all / we_tot)) if (wk_tot and we_tot) else np.nan,
            "interpretation": f"Weekday {wk_all}/{wk_tot} ({wk_all/wk_tot*100:.1f}%) vs Weekend {we_all}/{we_tot} ({we_all/we_tot*100:.1f}%)",
            "limitations": "Proportions are nearly identical (~66.2% vs ~63.0%) and reflect persistent multi-day feed gaps.",
        }
    )

    ht_df = pd.DataFrame(tests)
    # Count ONLY active inferential tests (non-null raw_p_value) in family_size and BH FDR!
    ht_df["family_size"] = ht_df.groupby("family_name")["raw_p_value"].transform("count")
    ht_df["fdr_adjusted_p_value_family"] = np.nan
    for _, idx in ht_df.groupby("family_name").groups.items():
        ht_df.loc[idx, "fdr_adjusted_p_value_family"] = benjamini_hochberg(
            ht_df.loc[idx, "raw_p_value"].to_numpy(dtype=np.float64)
        )
    ht_df["fdr_adjusted_p_value_global"] = benjamini_hochberg(
        ht_df["raw_p_value"].to_numpy(dtype=np.float64)
    )
    ht_df["significant_fdr_0_05"] = ht_df["fdr_adjusted_p_value_family"].fillna(1.0) < 0.05
    ht_df.loc[ht_df["raw_p_value"].isna(), "significant_fdr_0_05"] = False
    return ht_df
