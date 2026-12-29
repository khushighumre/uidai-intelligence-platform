"""Chronological split definitions, horizon-aware validation purging, and expanding-window leakage guards."""

from __future__ import annotations

import pandas as pd

TRAIN_INITIAL_START = "2025-09-01"
TRAIN_INITIAL_END = "2025-11-09"
VAL_START = "2025-11-10"
VAL_END = "2025-11-29"
BOUNDARY_GAP_DATE = "2025-11-30"
TEST_START = "2025-12-01"
TEST_END = "2025-12-31"
STUDY_END = "2025-12-31"


def _classify_date_window(dt_series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(dt_series)
    out = pd.Series("out_of_study_range", index=dt.index, dtype="object")
    out[(dt >= pd.Timestamp(TRAIN_INITIAL_START)) & (dt <= pd.Timestamp(TRAIN_INITIAL_END))] = "train_initial"
    out[(dt >= pd.Timestamp(VAL_START)) & (dt <= pd.Timestamp(VAL_END))] = "validation"
    out[dt == pd.Timestamp(BOUNDARY_GAP_DATE)] = "boundary_gap"
    out[(dt >= pd.Timestamp(TEST_START)) & (dt <= pd.Timestamp(TEST_END))] = "test"
    return out


def assign_origin_and_target_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Annotate forecast rows with chronological splits and horizon-aware validation purging.

    Primary held-out test targets span 2025-12-01 through 2025-12-31.
    - For h=1, validation origins 2025-11-10..2025-11-29 target 2025-11-11..2025-11-30 (< 2025-12-01),
      so 0 validation rows overlap December test targets.
    - For h=7, candidate validation origins 2025-11-24..2025-11-29 target 2025-12-01..2025-12-06;
      those rows are marked `validation_purged_dec_overlap=True` and excluded from model selection.
    """
    out = df.copy()
    out["forecast_origin_date"] = pd.to_datetime(out["forecast_origin_date"])
    out["target_date"] = pd.to_datetime(out["target_date"])

    out["origin_split"] = _classify_date_window(out["forecast_origin_date"])
    out["target_window"] = _classify_date_window(out["target_date"])
    out["target_in_study_range"] = out["target_date"] <= pd.Timestamp(STUDY_END)
    out["is_cross_boundary_target"] = (out["origin_split"] != out["target_window"]) | (~out["target_in_study_range"])

    out["validation_purged_dec_overlap"] = (out["origin_split"] == "validation") & (
        out["target_date"] >= pd.Timestamp(TEST_START)
    )
    out["effective_split"] = out["origin_split"].where(
        ~out["validation_purged_dec_overlap"], other="validation_purged_dec_overlap"
    )
    return out


def get_expanding_training_mask(
    df: pd.DataFrame,
    eval_origin_date: str | pd.Timestamp,
    target_name: str | None = None,
    horizon: int | None = None,
    geography_level: str | None = None,
    geography_id: str | None = None,
) -> pd.Series:
    """Return boolean mask of historical rows safe to train on when forecasting from `eval_origin_date`.

    Core chronological invariant: a training pair (u, u + h) is eligible ONLY if its realized
    target_date <= eval_origin_date, target_date <= STUDY_END, target_observed is True,
    and eligible_origin is True. This prevents future outcomes and cross-boundary targets
    from entering training prematurely.
    """
    cutoff = pd.Timestamp(eval_origin_date)
    td = pd.to_datetime(df["target_date"])
    mask = (td <= cutoff) & (td <= pd.Timestamp(STUDY_END)) & (df["target_observed"].eq(True))
    if "eligible_origin" in df.columns:
        mask &= df["eligible_origin"].eq(True)
    if target_name is not None:
        mask &= df["target_name"] == target_name
    if horizon is not None:
        mask &= df["forecast_horizon"] == horizon
    if geography_level is not None:
        mask &= df["geography_level"] == geography_level
    if geography_id is not None:
        mask &= df["geography_id"] == geography_id
    return mask


_REQUIRED_SPLIT_COLS = {
    "origin_split",
    "effective_split",
    "validation_purged_dec_overlap",
    "target_in_study_range",
}


def get_validation_eval_mask(df: pd.DataFrame) -> pd.Series:
    """Strict mask of uncontaminated validation rows enforcing effective_split and target boundaries."""
    work = df if _REQUIRED_SPLIT_COLS.issubset(df.columns) else assign_origin_and_target_splits(df)
    return (
        (work["effective_split"] == "validation")
        & (work["origin_split"] == "validation")
        & (~work["validation_purged_dec_overlap"].eq(True))
        & (pd.to_datetime(work["target_date"]) < pd.Timestamp(TEST_START))
        & work["target_in_study_range"].eq(True)
        & work["target_observed"].eq(True)
        & work["eligible_origin"].eq(True)
    )


def get_test_eval_mask(df: pd.DataFrame) -> pd.Series:
    """Strict mask of held-out December test rows enforcing effective_split and target boundaries."""
    work = df if _REQUIRED_SPLIT_COLS.issubset(df.columns) else assign_origin_and_target_splits(df)
    return (
        (work["effective_split"] == "test")
        & (work["origin_split"] == "test")
        & (~work["validation_purged_dec_overlap"].eq(True))
        & (pd.to_datetime(work["target_date"]) >= pd.Timestamp(TEST_START))
        & work["target_in_study_range"].eq(True)
        & work["target_observed"].eq(True)
        & work["eligible_origin"].eq(True)
    )


def summarize_chronological_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize candidate, purged-overlap, remaining unpurged, and scorable target counts per split."""
    if df.empty:
        return pd.DataFrame()
    work = df if "validation_purged_dec_overlap" in df.columns else assign_origin_and_target_splits(df)
    grp_cols = ["target_name", "forecast_horizon", "geography_level", "origin_split"]
    rows = []
    for keys, sub in work.groupby(grp_cols, sort=True):
        t_name, h, g_lvl, o_split = keys
        elig = sub[sub["eligible_origin"]]
        purged = elig[elig["validation_purged_dec_overlap"]]
        unpurged = elig[~elig["validation_purged_dec_overlap"]]
        in_range = unpurged[unpurged["target_in_study_range"]]
        span_src = unpurged if not unpurged.empty else sub
        rows.append(
            {
                "target_name": t_name,
                "forecast_horizon": int(h),
                "geography_level": g_lvl,
                "origin_split": o_split,
                "total_rows": int(len(sub)),
                "eligible_origin_rows": int(len(elig)),
                "purged_validation_dec_overlap_rows": int(len(purged)),
                "remaining_unpurged_origin_rows": int(len(unpurged)),
                "in_study_range_rows": int(len(in_range)),
                "out_of_study_range_rows": int((~unpurged["target_in_study_range"]).sum()),
                "cross_boundary_target_rows": int(unpurged["is_cross_boundary_target"].sum()),
                "scorable_observed_targets": int(in_range["target_observed"].sum()),
                "purged_scorable_targets_excluded": int((purged["target_in_study_range"] & purged["target_observed"]).sum()),
                "unobserved_in_range_targets": int((~in_range["target_observed"]).sum()),
                "min_origin_date": span_src["forecast_origin_date"].min().strftime("%Y-%m-%d"),
                "max_origin_date": span_src["forecast_origin_date"].max().strftime("%Y-%m-%d"),
                "min_target_date": span_src["target_date"].min().strftime("%Y-%m-%d"),
                "max_target_date": span_src["target_date"].max().strftime("%Y-%m-%d"),
                "purged_origin_range": (
                    f"{purged['forecast_origin_date'].min().strftime('%Y-%m-%d')}..{purged['forecast_origin_date'].max().strftime('%Y-%m-%d')}"
                    if not purged.empty
                    else "none"
                ),
                "purged_target_range": (
                    f"{purged['target_date'].min().strftime('%Y-%m-%d')}..{purged['target_date'].max().strftime('%Y-%m-%d')}"
                    if not purged.empty
                    else "none"
                ),
            }
        )
    return pd.DataFrame(rows)
