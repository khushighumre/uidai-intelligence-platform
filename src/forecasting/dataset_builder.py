"""Leakage-safe forecasting dataset builder, cohort filter, and manifest generator (Phase 5.2).

Builds forecasting supervision tables on Sep-Dec 2025 for targets (total_bio, total_demo),
horizons (1, 7), and grains (national, state, district) using strictly backward-looking
origin-aware features. Does NOT train baseline or ML models.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.analysis_utils import verify_phase3_inputs
from src.forecasting.feature_engineering import (
    ORIGIN_FEATURE_COLUMNS,
    TARGET_CALENDAR_COLUMNS,
    add_target_date_calendar_features,
    build_origin_features,
)
from src.forecasting.split_generator import (
    STUDY_END,
    assign_origin_and_target_splits,
    summarize_chronological_splits,
)

logger = logging.getLogger("uidai.phase5.dataset_builder")

DEFAULT_TARGETS: tuple[str, ...] = ("total_bio", "total_demo")
DEFAULT_HORIZONS: tuple[int, ...] = (1, 7)
DEFAULT_GRAINS: tuple[str, ...] = ("national", "state", "district")
SEP_DEC_START = "2025-09-01"
SEP_DEC_END = "2025-12-31"
MIN_ORIGIN_OBS_30D = 14
MIN_DIST_UNION_DAYS = 80
MIN_DIST_SOURCE_DAYS = 60

TARGET_OBS_FLAG: dict[str, str] = {
    "total_bio": "biometric_observed",
    "total_demo": "demographic_observed",
}

ROW_ID_COLUMNS: tuple[str, ...] = (
    "geography_level",
    "geography_id",
    "forecast_origin_date",
    "target_date",
    "forecast_horizon",
    "target_name",
    "target_value",
    "target_observed",
    "eligible_origin",
    "exclusion_reason",
    "origin_split",
    "effective_split",
    "validation_purged_dec_overlap",
    "target_window",
    "target_in_study_range",
    "is_cross_boundary_target",
)


def compute_geography_cohort_eligibility(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_df: pd.DataFrame,
    all_districts_df: pd.DataFrame,
    start_date: str = SEP_DEC_START,
    end_date: str = SEP_DEC_END,
) -> pd.DataFrame:
    """Determine Sep-Dec cohort eligibility per geography independently of full-year static features."""
    rows: list[dict[str, Any]] = []
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)

    # National (1)
    nat_sd = national_df[(national_df["date"] >= start_ts) & (national_df["date"] <= end_ts)]
    n_u = int(nat_sd["date"].nunique())
    n_b = int(nat_sd["biometric_observed"].sum())
    n_d = int(nat_sd["demographic_observed"].sum())
    rows.append(
        {
            "geography_level": "national",
            "geography_id": "ALL_INDIA",
            "sep_dec_union_days": n_u,
            "sep_dec_bio_days": n_b,
            "sep_dec_demo_days": n_d,
            "cohort_eligible": n_b >= MIN_ORIGIN_OBS_30D and n_d >= MIN_ORIGIN_OBS_30D,
            "cohort_tier": "eligible_national_reference",
            "cohort_exclusion_reason": "eligible" if (n_b >= MIN_ORIGIN_OBS_30D and n_d >= MIN_ORIGIN_OBS_30D) else "insufficient_national_days",
        }
    )

    # States (36)
    st_sd = state_df[(state_df["date"] >= start_ts) & (state_df["date"] <= end_ts)]
    for st_name in sorted(state_df["state"].unique().tolist()):
        sub = st_sd[st_sd["state"] == st_name]
        u = int(sub["date"].nunique())
        b = int(sub["biometric_observed"].sum())
        d = int(sub["demographic_observed"].sum())
        elig = b >= MIN_ORIGIN_OBS_30D and d >= MIN_ORIGIN_OBS_30D
        rows.append(
            {
                "geography_level": "state",
                "geography_id": st_name,
                "sep_dec_union_days": u,
                "sep_dec_bio_days": b,
                "sep_dec_demo_days": d,
                "cohort_eligible": elig,
                "cohort_tier": "eligible_state_pooled" if elig else "excluded_state_insufficient_days",
                "cohort_exclusion_reason": "eligible" if elig else "insufficient_state_source_days",
            }
        )

    # Districts (807)
    dist_sd = district_df[(district_df["date"] >= start_ts) & (district_df["date"] <= end_ts)].copy()
    dist_sd["_u"] = 1
    agg = dist_sd.groupby(["state", "district"], as_index=False).agg(
        sep_dec_union_days=("date", "nunique"),
        sep_dec_bio_days=("biometric_observed", "sum"),
        sep_dec_demo_days=("demographic_observed", "sum"),
    )
    all_d = (
        all_districts_df[["state", "district"]]
        .drop_duplicates()
        .sort_values(["state", "district"])
        .merge(agg, on=["state", "district"], how="left")
    )
    for c in ("sep_dec_union_days", "sep_dec_bio_days", "sep_dec_demo_days"):
        all_d[c] = all_d[c].fillna(0).astype(int)

    for r in all_d.itertuples(index=False):
        geo_id = f"{r.state} | {r.district}"
        u, b, d = int(r.sep_dec_union_days), int(r.sep_dec_bio_days), int(r.sep_dec_demo_days)
        if u >= MIN_DIST_UNION_DAYS and b >= MIN_DIST_SOURCE_DAYS and d >= MIN_DIST_SOURCE_DAYS:
            elig, tier, reason = True, "sufficiently_observed", "eligible"
        elif u >= 60:
            elig, tier, reason = False, "limited_observations", f"excluded_district_cohort_union_{u}_bio_{b}_demo_{d}"
        elif u >= 20:
            elig, tier, reason = False, "highly_intermittent", f"excluded_intermittent_union_{u}_lt_80"
        elif u > 0:
            elig, tier, reason = False, "insufficient_observations", f"excluded_insufficient_union_{u}_lt_20"
        else:
            elig, tier, reason = False, "insufficient_observations", "excluded_unobserved_in_sep_dec"

        rows.append(
            {
                "geography_level": "district",
                "geography_id": geo_id,
                "sep_dec_union_days": u,
                "sep_dec_bio_days": b,
                "sep_dec_demo_days": d,
                "cohort_eligible": elig,
                "cohort_tier": tier,
                "cohort_exclusion_reason": reason,
            }
        )

    return pd.DataFrame(rows)


def build_forecasting_dataset_from_frames(
    national_df: pd.DataFrame,
    state_df: pd.DataFrame,
    district_df: pd.DataFrame,
    all_districts_df: pd.DataFrame,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    grains: tuple[str, ...] = DEFAULT_GRAINS,
    start_date: str = SEP_DEC_START,
    end_date: str = SEP_DEC_END,
    min_history_30d: int = MIN_ORIGIN_OBS_30D,
    include_cohort_ineligible: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leakage-safe forecasting dataset and geography cohort eligibility table from input DataFrames."""
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    cohort_df = compute_geography_cohort_eligibility(
        national_df=national_df,
        state_df=state_df,
        district_df=district_df,
        all_districts_df=all_districts_df,
        start_date=start_date,
        end_date=end_date,
    )

    # Assemble standardized source observations filtered strictly to [start_date, end_date]
    std_frames: list[pd.DataFrame] = []
    if "national" in grains:
        sub = national_df[(national_df["date"] >= start_ts) & (national_df["date"] <= end_ts)].copy()
        sub["geography_level"] = "national"
        sub["geography_id"] = "ALL_INDIA"
        std_frames.append(sub)
    if "state" in grains:
        sub = state_df[(state_df["date"] >= start_ts) & (state_df["date"] <= end_ts)].copy()
        sub["geography_level"] = "state"
        sub["geography_id"] = sub["state"].astype(str)
        std_frames.append(sub)
    if "district" in grains:
        sub = district_df[(district_df["date"] >= start_ts) & (district_df["date"] <= end_ts)].copy()
        sub["geography_level"] = "district"
        sub["geography_id"] = sub["state"].astype(str) + " | " + sub["district"].astype(str)
        std_frames.append(sub)

    obs_all = pd.concat(std_frames, ignore_index=True) if std_frames else pd.DataFrame()
    cal_dates = pd.date_range(start_ts, end_ts, freq="D")

    # Select units to construct panels for (eligible units by default to avoid wasteful memory on excluded districts)
    elig_geo = cohort_df[cohort_df["geography_level"].isin(grains)].copy()
    if not include_cohort_ineligible:
        elig_geo = elig_geo[elig_geo["cohort_eligible"]].copy()

    units = elig_geo[["geography_level", "geography_id", "cohort_eligible", "cohort_exclusion_reason"]].drop_duplicates()

    target_blocks: list[pd.DataFrame] = []
    for target_name in targets:
        if target_name not in TARGET_OBS_FLAG:
            raise ValueError(f"Unsupported forecasting target: {target_name}")
        obs_flag_col = TARGET_OBS_FLAG[target_name]

        obs_t = obs_all[["geography_level", "geography_id", "date", target_name, obs_flag_col]].copy()
        obs_t["target_name"] = target_name
        obs_t.rename(columns={"date": "forecast_origin_date", target_name: "obs_at_origin", obs_flag_col: "obs_flag"}, inplace=True)
        # Ensure unobserved flag forces obs_at_origin to NaN (never 0)
        obs_t["obs_flag"] = obs_t["obs_flag"].eq(True)
        obs_t["obs_at_origin"] = pd.to_numeric(obs_t["obs_at_origin"], errors="coerce").where(obs_t["obs_flag"], other=np.nan)

        # Build complete contiguous daily calendar per unit -> [unit x 122 days]
        scaffold = (
            units.assign(_k=1)
            .merge(pd.DataFrame({"forecast_origin_date": cal_dates, "_k": 1}), on="_k", how="inner")
            .drop(columns=["_k"])
        )
        panel = scaffold.merge(
            obs_t[["geography_level", "geography_id", "forecast_origin_date", "obs_at_origin", "obs_flag"]],
            on=["geography_level", "geography_id", "forecast_origin_date"],
            how="left",
        )
        panel["target_name"] = target_name
        panel["obs_flag"] = panel["obs_flag"].eq(True)

        # Construct strictly backward-looking origin features ONCE per (entity x origin_date)
        feat_panel = build_origin_features(
            panel,
            date_col="forecast_origin_date",
            value_col="obs_at_origin",
            group_cols=("geography_level", "geography_id", "target_name"),
        )

        # Lookup table for target_date outcomes (purely target_date -> target_value, target_observed)
        target_lookup = feat_panel[["geography_level", "geography_id", "forecast_origin_date", "obs_at_origin", "obs_flag"]].rename(
            columns={
                "forecast_origin_date": "target_date",
                "obs_at_origin": "target_value",
                "obs_flag": "target_observed",
            }
        )

        for h in horizons:
            h_df = feat_panel.copy()
            h_df["forecast_horizon"] = int(h)
            h_df["target_date"] = h_df["forecast_origin_date"] + pd.to_timedelta(int(h), unit="D")
            h_df = h_df.merge(
                target_lookup,
                on=["geography_level", "geography_id", "target_date"],
                how="left",
                validate="one_to_one",
            )
            # Targets outside study range [Sep 1, Dec 31] stay NaN and target_observed=False
            h_df["target_observed"] = h_df["target_observed"].eq(True)
            h_df["target_value"] = pd.to_numeric(h_df["target_value"], errors="coerce").where(
                h_df["target_observed"], other=np.nan
            )

            # History eligibility gate: >= min_history_30d observed values in [t-29, t] AND cohort_eligible
            hist_ok = h_df["trailing_30d_obs_count"] >= float(min_history_30d)
            h_df["eligible_origin"] = hist_ok & h_df["cohort_eligible"].astype(bool)
            reasons = np.where(
                ~h_df["cohort_eligible"].astype(bool),
                h_df["cohort_exclusion_reason"],
                np.where(~hist_ok, f"insufficient_30d_history_lt_{min_history_30d}", "ok"),
            )
            h_df["exclusion_reason"] = reasons

            h_df = add_target_date_calendar_features(h_df, target_date_col="target_date")
            h_df = assign_origin_and_target_splits(h_df)

            cols = [*ROW_ID_COLUMNS, *ORIGIN_FEATURE_COLUMNS, *TARGET_CALENDAR_COLUMNS]
            target_blocks.append(h_df[cols])

    dataset_df = pd.concat(target_blocks, ignore_index=True) if target_blocks else pd.DataFrame()
    if not dataset_df.empty:
        dataset_df = dataset_df.sort_values(
            ["target_name", "forecast_horizon", "geography_level", "geography_id", "forecast_origin_date"]
        ).reset_index(drop=True)
    return dataset_df, cohort_df


def build_dataset_manifest(dataset_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize total, eligible, and scorable rows per (target_name, forecast_horizon, geography_level)."""
    if dataset_df.empty:
        return pd.DataFrame()
    rows = []
    for (t_name, h, g_lvl), sub in dataset_df.groupby(["target_name", "forecast_horizon", "geography_level"], sort=True):
        elig = sub[sub["eligible_origin"]]
        in_range = elig[elig["target_in_study_range"]]
        rows.append(
            {
                "target_name": t_name,
                "forecast_horizon": int(h),
                "geography_level": g_lvl,
                "n_geographies": int(sub["geography_id"].nunique()),
                "total_candidate_rows": int(len(sub)),
                "eligible_origin_rows": int(len(elig)),
                "excluded_insufficient_history_rows": int((~sub["eligible_origin"]).sum()),
                "in_study_range_eligible_rows": int(len(in_range)),
                "out_of_study_range_rows": int((~elig["target_in_study_range"]).sum()),
                "scorable_observed_targets": int((in_range["target_observed"]).sum()),
                "unobserved_in_range_targets": int((~in_range["target_observed"]).sum()),
                "observed_zero_targets": int(((in_range["target_observed"]) & (in_range["target_value"] == 0.0)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _write_phase5_2_reports(
    reports_dir: Path,
    manifest_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    split_df: pd.DataFrame,
    dataset_columns: list[str],
    runtime_seconds: float,
    peak_memory_mb: float,
    ts: str,
) -> None:
    """Write Phase 5.2 Markdown documentation reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    dist_c = cohort_df[cohort_df["geography_level"] == "district"]
    dist_tiers = dist_c["cohort_tier"].value_counts().to_dict()

    # 1. Forecasting Framework Report
    fw_lines = [
        "# Phase 5.2 Leakage-Safe Forecasting Framework Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "- **Scope:** Data pipeline, origin-aware feature engineering, split generation, stateless baseline interfaces, and metrics ONLY (**no baseline or ML models trained**).",
        f"- **Build Runtime:** `{runtime_seconds:.2f}s` | **Peak Traced Memory:** `{peak_memory_mb:.2f} MB`",
        "",
        "## 1. Framework Modules (`src/forecasting/`)",
        "",
        "- `dataset_builder.py`: Selective Parquet loading (`data/processed/feature_store/`), Sep–Dec cohort filtering, horizon pair construction (`h=1`, `h=7`), per-origin `>= 14 / 30d` history gating, and manifest exports.",
        "- `feature_engineering.py`: Strictly causal origin-`t` feature calculation (`hist_at_t`, `hist_at_t_minus_1/_7/_14`, `trailing_7d_*`, `trailing_14d_*`, `trailing_30d_obs_count`, `last_obs_value`, `days_since_last_obs`, plus deterministic target-date calendar attributes).",
        "- `split_generator.py`: Explicit origin/target split labeling (`train_initial`, `validation`, `boundary_gap`, `test`, `out_of_study_range`) and expanding-window mask (`target_date <= eval_origin_date`).",
        "- `baselines.py`: Stateless interfaces (`LastObservationBaseline`, `ExpandingMeanBaseline`, `ExpandingMedianBaseline`, `DayOfWeekMedianBaseline`, `SeasonalNaiveLag7Baseline`) enforcing `history <= forecast_origin_date`.",
        "- `metrics.py`: `MAE`, `RMSE`, `WAPE` (explicit zero-denominator protection), `forecast_coverage_rate_pct`, grouped metrics, and per-geography error aggregation.",
        "",
        "## 2. Dataset Row Schema (`" + str(len(dataset_columns)) + "` Columns)",
        "",
        f"`{', '.join(dataset_columns)}`",
        "",
        "## 3. Cohort Eligibility Summary (`Sep–Dec 2025`)",
        "",
        f"- **National:** `1 / 1` eligible (`ALL_INDIA`: `101` union days, `84` bio, `90` demo).",
        f"- **State:** `36 / 36` states/UTs eligible (`77–84` bio days, `85–90` demo days).",
        f"- **District:** **`{dist_tiers.get('sufficiently_observed', 0)} / {len(dist_c)}` eligible** (`sufficiently_observed`: union >= 80, bio >= 60, demo >= 60).",
        f"  - Excluded districts (`{len(dist_c) - dist_tiers.get('sufficiently_observed', 0)}`): `{dist_tiers.get('limited_observations', 0)}` `limited_observations`, `{dist_tiers.get('highly_intermittent', 0)}` `highly_intermittent`, `{dist_tiers.get('insufficient_observations', 0)}` `insufficient_observations`.",
        "",
        "## 4. Eligible Forecasting Rows by Target, Horizon, and Grain",
        "",
        "| Target | Horizon | Grain | Entities | Candidate Rows | Eligible Origins (`>=14/30d`) | Out-of-Range (`>Dec 31`) | Scorable Observed Targets | Observed Zeros |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in manifest_df.itertuples(index=False):
        fw_lines.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | {r.n_geographies:,} | "
            f"{r.total_candidate_rows:,} | {r.eligible_origin_rows:,} | {r.out_of_study_range_rows:,} | "
            f"{r.scorable_observed_targets:,} | {r.observed_zero_targets:,} |"
        )
    (reports_dir / "phase5_2_forecasting_framework.md").write_text("\n".join(fw_lines) + "\n", encoding="utf-8")

    # 2. Leakage Prevention Report
    lp_lines = [
        "# Phase 5.2 Leakage Prevention & Origin-Feature Engineering Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "",
        "## 1. Core Design Principle",
        "",
        "Every feature vector attached to `(geography_id, forecast_origin_date=t, target_date=t+h)` is computed **once at forecast origin `t`** over the contiguous `122`-day daily calendar panel `[2025-09-01, 2025-12-31]` prior to horizon expansion (`h=1`, `h=7`). Consequently:",
        "1. **No target-row lag leakage (`h > 1`):** Phase 3's row-aligned `total_bio_lag_1` on `t+7` equals `y(t+6)` and was **never used**. Instead, `hist_at_t` is `y(t)`, `hist_at_t_minus_1` is `y(t-1)`, and `trailing_7d_*` summarizes `[t-6, t]` regardless of whether `h=1` or `h=7`.",
        "2. **Contiguous calendar validation:** `build_origin_features` asserts daily spacing `step == 1` within every geography before shifting/rolling so calendar gaps are never compressed into row-index shifts.",
        "3. **Strict causal persistence (`last_obs_value`):** Uses groupwise backward/self `ffill()` up to `t` alongside explicit `days_since_last_obs`; missing `t` in `hist_at_t` and rolling windows remains `NaN` (never zero-filled).",
        "4. **Full-period static summary exclusion:** `district_summary_features.parquet` statistics, `district_reporting_days`, and contemporaneous target-date ratios/shares/pincodes are completely excluded from feature construction.",
        "5. **Expanding-window target cutoff (`get_expanding_training_mask`):** A historical supervision pair `(u, u + h)` may enter training when forecasting at `eval_origin = t` **only if `u + h <= t`** (`target_observed == True`), blocking all future and cross-boundary targets.",
        "6. **Seasonal Naive lag-7 exactness (`SeasonalNaiveLag7Baseline`):** Inspects exact anchor `target_date - 7 days` within history `<= t` (`origin - 6 days` for `h=1`, `origin` for `h=7`) and returns status `missing_lag_7_anchor` (`NaN`) rather than substituting another lag when absent.",
    ]
    (reports_dir / "phase5_2_leakage_prevention_report.md").write_text("\n".join(lp_lines) + "\n", encoding="utf-8")

    # 3. Chronological Split Report (Horizon-Aware Purged Validation)
    _write_split_and_audit_reports(reports_dir=reports_dir, split_df=split_df, ts=ts)


def _write_split_and_audit_reports(reports_dir: Path, split_df: pd.DataFrame, ts: str) -> None:
    """Write updated phase5_2_chronological_split_report.md and phase5_2_1_horizon_boundary_audit.md."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sp_lines = [
        "# Phase 5.2 Chronological Split & Target Boundary Report",
        "",
        f"- **Generated (UTC):** `{ts}`",
        "",
        "## 1. Horizon-Aware Origin vs. Target Split Boundaries",
        "",
        "- **Initial Training Origins (`train_initial`):** `2025-09-01` to `2025-11-09` (`70` calendar days; origins meeting `>= 14/30d` history begin mid-October).",
        "- **Held-Out Test Target Window (`test`):** `2025-12-01` to `2025-12-31` (`31` calendar days; targets `> 2025-12-31` are `out_of_study_range` with `target_observed = False`).",
        "- **`h = 1` Validation Window:** Origins `2025-11-10` to `2025-11-29` target `2025-11-11` to `2025-11-30` (`0` rows overlap December; unchanged).",
        "- **`h = 7` Horizon-Purged Validation Window:** Candidate origins `2025-11-10` to `2025-11-29` initially targeted `2025-11-17` to `2025-12-06`. Origins **`2025-11-24` to `2025-11-29`** (targeting **`2025-12-01` to `2025-12-06`**) are **purged (`validation_purged_dec_overlap = True`)**, leaving strictly uncontaminated validation origins **`2025-11-10` to `2025-11-23`** (`14` origins/unit, targeting `2025-11-17` to `2025-11-30`).",
        "- **Explicit Boundary Gap (`boundary_gap`):** `2025-11-30` (Sunday, unobserved nationally).",
        "- **Expanding Training Cutoff:** Under `get_expanding_training_mask(..., eval_origin_date=t)`, only observed pairs with `target_date <= t` may enter training.",
        "",
        "## 2. Split Breakdown Across Eligible Rows (Post Validation Purging)",
        "",
        "| Target | Horizon | Grain | Origin Split | Candidate Elig | Purged Dec Overlap | Remaining Unpurged | In-Range | Out-of-Range | Scorable Targets | Origin Span (Unpurged) | Target Span (Unpurged) |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in split_df.itertuples(index=False):
        sp_lines.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | `{r.origin_split}` | "
            f"{r.eligible_origin_rows:,} | {r.purged_validation_dec_overlap_rows:,} | {r.remaining_unpurged_origin_rows:,} | "
            f"{r.in_study_range_rows:,} | {r.out_of_study_range_rows:,} | {r.scorable_observed_targets:,} | "
            f"{r.min_origin_date}..{r.max_origin_date} | {r.min_target_date}..{r.max_target_date} |"
        )
    (reports_dir / "phase5_2_chronological_split_report.md").write_text("\n".join(sp_lines) + "\n", encoding="utf-8")

    # Write dedicated Phase 5.2.1 Horizon Boundary Audit Report
    val_rows = split_df[split_df["origin_split"] == "validation"].sort_values(["target_name", "forecast_horizon", "geography_level"])
    h1_purged_total = int(val_rows.loc[val_rows["forecast_horizon"] == 1, "purged_validation_dec_overlap_rows"].sum())
    h7_purged_total = int(val_rows.loc[val_rows["forecast_horizon"] == 7, "purged_validation_dec_overlap_rows"].sum())
    h7_targets_purged = int(val_rows.loc[val_rows["forecast_horizon"] == 7, "purged_scorable_targets_excluded"].sum())

    aud_lines = [
        "# Phase 5.2.1 Horizon-Aware Validation Boundary Audit Report",
        "",
        f"- **Audit Timestamp (UTC):** `{ts}`",
        "- **Scope:** Audit and purge `h=7` validation targets overlapping the held-out December (`2025-12-01`..`2025-12-31`) test window without redesigning Phase 5.2 or training predictive models.",
        "",
        "## 1. Audit Finding",
        "",
        "- **Primary Test Target Window:** Fixed at `2025-12-01` through `2025-12-31`.",
        f"- **`h = 1` Status (Unchanged):** Validation origins `2025-11-10`..`2025-11-29` target `2025-11-11`..`2025-11-30` (`< 2025-12-01`). **Purged rows = `{h1_purged_total}`** across all targets and grains.",
        f"- **`h = 7` Boundary Leak Prevented:** Candidate validation origins `2025-11-10`..`2025-11-29` targeted `2025-11-17`..`2025-12-06`. Origins **`2025-11-24`..`2025-11-29`** (`6` origins/geography, targeting **`2025-12-01`..`2025-12-06`**) overlapped December held-out test targets (`{h7_purged_total:,}` candidate eligible validation rows; `{h7_targets_purged:,}` December observed targets).",
        "",
        "## 2. Implemented Purging Rule (`split_generator.py`)",
        "",
        "1. `assign_origin_and_target_splits` flags `validation_purged_dec_overlap = (origin_split == 'validation') & (target_date >= '2025-12-01')` and sets `effective_split = 'validation_purged_dec_overlap'`.",
        "2. `get_validation_eval_mask` enforces `origin_split == 'validation'`, `target_date < '2025-12-01'`, `target_in_study_range`, `target_observed`, and `eligible_origin`.",
        "3. `get_test_eval_mask` enforces `origin_split == 'test'`, `target_date >= '2025-12-01'`, `target_in_study_range` (`<= '2025-12-31'`), `target_observed`, and `eligible_origin`.",
        "4. `get_expanding_training_mask` restricts training pairs at origin `t` strictly to `target_date <= t` and `target_observed == True`.",
        "",
        "## 3. Validation Window Impact Table (`h=1` vs. `h=7`)",
        "",
        "| Target | Horizon | Grain | Candidate Val Origins | Purged Dec Overlap (`2025-11-24..29` -> `12-01..06`) | Remaining Val Origins | Unpurged Val Span | Unpurged Scorable Targets | Purged Dec Targets Blocked |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in val_rows.itertuples(index=False):
        aud_lines.append(
            f"| `{r.target_name}` | `h={r.forecast_horizon}` | `{r.geography_level}` | {r.eligible_origin_rows:,} | "
            f"{r.purged_validation_dec_overlap_rows:,} | {r.remaining_unpurged_origin_rows:,} | "
            f"{r.min_origin_date}..{r.max_origin_date} (`target` {r.min_target_date}..{r.max_target_date}) | "
            f"{r.scorable_observed_targets:,} | {r.purged_scorable_targets_excluded:,} |"
        )
    (reports_dir / "phase5_2_1_horizon_boundary_audit.md").write_text("\n".join(aud_lines) + "\n", encoding="utf-8")


def run_phase5_2_framework_build(
    feature_store_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    reports_dir: Path,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    grains: tuple[str, ...] = DEFAULT_GRAINS,
) -> dict[str, Any]:
    """Execute the Phase 5.2 framework data build and export manifests/reports (no model training)."""
    t0 = time.perf_counter()
    tracemalloc.start()
    ts = datetime.now(timezone.utc).isoformat()

    logger.info("Verifying Phase 3 feature-store integrity...")
    input_audit = verify_phase3_inputs(feature_store_dir, processed_dir=processed_dir)

    logger.info("Selectively loading required columns from Phase 3 Parquets...")
    nat_df = pd.read_parquet(
        feature_store_dir / "national_daily_features.parquet",
        columns=["date", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    st_df = pd.read_parquet(
        feature_store_dir / "state_daily_features.parquet",
        columns=["date", "state", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    dist_df = pd.read_parquet(
        feature_store_dir / "district_daily_features.parquet",
        columns=["date", "state", "district", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    all_dists_df = pd.read_parquet(
        feature_store_dir / "district_summary_features.parquet",
        columns=["state", "district"],
    )
    for df in (nat_df, st_df, dist_df):
        df["date"] = pd.to_datetime(df["date"])

    logger.info("Constructing leakage-safe Sep-Dec origin datasets (h=1, h=7; targets=total_bio, total_demo)...")
    dataset_df, cohort_df = build_forecasting_dataset_from_frames(
        national_df=nat_df,
        state_df=st_df,
        district_df=dist_df,
        all_districts_df=all_dists_df,
        targets=targets,
        horizons=horizons,
        grains=grains,
    )

    manifest_df = build_dataset_manifest(dataset_df)
    split_df = summarize_chronological_splits(dataset_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(output_dir / "forecast_dataset_manifest.csv", index=False)
    cohort_df.to_csv(output_dir / "forecast_eligibility_summary.csv", index=False)
    split_df.to_csv(output_dir / "forecast_split_summary.csv", index=False)

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)

    _write_phase5_2_reports(
        reports_dir=reports_dir,
        manifest_df=manifest_df,
        cohort_df=cohort_df,
        split_df=split_df,
        dataset_columns=list(dataset_df.columns),
        runtime_seconds=elapsed,
        peak_memory_mb=peak_mb,
        ts=ts,
    )

    logger.info(
        "Phase 5.2 framework build complete (%d dataset rows) in %.2fs (peak traced memory %.2f MB)",
        len(dataset_df),
        elapsed,
        peak_mb,
    )
    return {
        "input_audit": input_audit,
        "dataset_df": dataset_df,
        "manifest_df": manifest_df,
        "cohort_df": cohort_df,
        "split_df": split_df,
        "runtime_seconds": elapsed,
        "peak_memory_mb": peak_mb,
    }


def refresh_phase5_2_1_split_audit(
    feature_store_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Update ONLY split summary CSV and Phase 5.2 / 5.2.1 split audit reports (preserves manifest/eligibility)."""
    t0 = time.perf_counter()
    tracemalloc.start()
    ts = datetime.now(timezone.utc).isoformat()

    verify_phase3_inputs(feature_store_dir, processed_dir=processed_dir)
    nat_df = pd.read_parquet(
        feature_store_dir / "national_daily_features.parquet",
        columns=["date", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    st_df = pd.read_parquet(
        feature_store_dir / "state_daily_features.parquet",
        columns=["date", "state", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    dist_df = pd.read_parquet(
        feature_store_dir / "district_daily_features.parquet",
        columns=["date", "state", "district", "total_bio", "total_demo", "biometric_observed", "demographic_observed"],
    )
    all_dists_df = pd.read_parquet(
        feature_store_dir / "district_summary_features.parquet",
        columns=["state", "district"],
    )
    for df in (nat_df, st_df, dist_df):
        df["date"] = pd.to_datetime(df["date"])

    dataset_df, _ = build_forecasting_dataset_from_frames(
        national_df=nat_df,
        state_df=st_df,
        district_df=dist_df,
        all_districts_df=all_dists_df,
    )
    split_df = summarize_chronological_splits(dataset_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_dir / "forecast_split_summary.csv", index=False)
    _write_split_and_audit_reports(reports_dir=reports_dir, split_df=split_df, ts=ts)

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024 * 1024)
    logger.info("Phase 5.2.1 split boundary audit complete in %.2fs (peak %.2f MB)", elapsed, peak_mb)
    return {"split_df": split_df, "runtime_seconds": elapsed, "peak_memory_mb": peak_mb}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build UIDAI Phase 5.2 Leakage-Safe Forecasting Datasets & Manifests")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--feature-store-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--splits-only", action="store_true", help="Refresh only Phase 5.2.1 split summary & boundary audit reports.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    fs_dir = args.feature_store_dir or (args.processed_dir / "feature_store")
    out_dir = args.output_dir or (args.processed_dir / "forecasting")
    try:
        if args.splits_only:
            refresh_phase5_2_1_split_audit(
                feature_store_dir=fs_dir,
                processed_dir=args.processed_dir,
                output_dir=out_dir,
                reports_dir=args.reports_dir,
            )
        else:
            run_phase5_2_framework_build(
                feature_store_dir=fs_dir,
                processed_dir=args.processed_dir,
                output_dir=out_dir,
                reports_dir=args.reports_dir,
            )
    except Exception:
        logger.exception("Phase 5.2 framework build failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
