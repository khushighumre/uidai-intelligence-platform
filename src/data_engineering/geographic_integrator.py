"""Outer-join integration of biometric, demographic, and enrolment aggregates."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .aggregation import CATEGORY_SPECS, CategoryAggregationResult

LOGGER = logging.getLogger("uidai.phase3.integrator")


def _assert_unique_keys(df: pd.DataFrame, keys: list[str], label: str) -> None:
    if df.duplicated(subset=keys).any():
        dup_cnt = int(df.duplicated(subset=keys).sum())
        raise ValueError(f"Duplicate keys detected in {label} on {keys}: {dup_cnt} duplicate rows")


def compute_exact_union_pincode_metrics(
    agg_results: dict[str, CategoryAggregationResult],
    group_cols: list[str],
) -> pd.DataFrame:
    """Compute distinct active pincodes & multi-state pincodes across all sources at group_cols grain."""
    pin_frames: list[pd.DataFrame] = []
    for res in agg_results.values():
        tot_col = res.spec.total_column
        cols = [*group_cols, "pincode", "pincode_multi_state_flag", tot_col]
        sub = res.pincode_daily[cols].copy()
        sub["_has_activity"] = sub[tot_col] > 0
        pin_frames.append(sub[[*group_cols, "pincode", "pincode_multi_state_flag", "_has_activity"]])

    combined = pd.concat(pin_frames, ignore_index=True)
    del pin_frames

    union_pins = (
        combined.groupby([*group_cols, "pincode"], sort=False, as_index=False)
        .agg({"pincode_multi_state_flag": "max", "_has_activity": "max"})
    )
    del combined

    union_pins["_active_pin"] = np.where(union_pins["_has_activity"], union_pins["pincode"], pd.NA)
    union_pins["_multi_state_pin"] = np.where(union_pins["pincode_multi_state_flag"], union_pins["pincode"], pd.NA)

    metrics = (
        union_pins.groupby(group_cols, sort=True, as_index=False)
        .agg(
            active_pincodes=("_active_pin", "nunique"),
            observed_pincodes=("pincode", "nunique"),
            pincode_multi_state_count=("_multi_state_pin", "nunique"),
        )
    )
    metrics["active_pincodes"] = metrics["active_pincodes"].astype("Int64")
    metrics["observed_pincodes"] = metrics["observed_pincodes"].astype("Int64")
    metrics["pincode_multi_state_count"] = metrics["pincode_multi_state_count"].astype("Int64")
    return metrics


def integrate_district_daily(
    agg_results: dict[str, CategoryAggregationResult],
) -> pd.DataFrame:
    """Outer-join the three independently aggregated district-daily tables on (date, state, district)."""
    keys = ["date", "state", "district"]

    bio = agg_results["biometric"].district_daily[
        ["date", "state", "district", "bio_age_5_17", "bio_age_17_", "total_bio", "active_pincodes_bio"]
    ].copy()
    demo = agg_results["demographic"].district_daily[
        ["date", "state", "district", "demo_age_5_17", "demo_age_17_", "total_demo", "active_pincodes_demo"]
    ].copy()
    enroll = agg_results["enrolment"].district_daily[
        ["date", "state", "district", "age_0_5", "age_5_17", "age_18_greater", "total_enroll", "active_pincodes_enroll"]
    ].copy()

    _assert_unique_keys(bio, keys, "biometric_district_daily")
    _assert_unique_keys(demo, keys, "demographic_district_daily")
    _assert_unique_keys(enroll, keys, "enrolment_district_daily")

    bio["biometric_observed"] = True
    demo["demographic_observed"] = True
    enroll["enrolment_observed"] = True

    merged = bio.merge(demo, on=keys, how="outer", validate="one_to_one")
    merged = merged.merge(enroll, on=keys, how="outer", validate="one_to_one")

    for flag in ("biometric_observed", "demographic_observed", "enrolment_observed"):
        merged[flag] = merged[flag].eq(True)

    merged["observed_source_count"] = (
        merged["biometric_observed"].astype(np.int8)
        + merged["demographic_observed"].astype(np.int8)
        + merged["enrolment_observed"].astype(np.int8)
    ).astype(np.int8)
    merged["all_sources_observed"] = (
        merged["biometric_observed"]
        & merged["demographic_observed"]
        & merged["enrolment_observed"]
    )

    for spec in CATEGORY_SPECS.values():
        for col in (*spec.op_columns, spec.total_column, f"active_pincodes_{spec.short_name}"):
            merged[col] = merged[col].astype("Int64")

    pin_metrics = compute_exact_union_pincode_metrics(agg_results, group_cols=keys)
    _assert_unique_keys(pin_metrics, keys, "union_pincode_metrics_district")
    merged = merged.merge(pin_metrics, on=keys, how="left", validate="one_to_one")

    merged = merged.sort_values(keys).reset_index(drop=True)
    _assert_unique_keys(merged, keys, "integrated_district_daily")
    LOGGER.info("Integrated district_daily: %d rows across %d unique dates", len(merged), merged["date"].nunique())
    return merged


def integrate_state_daily(
    district_daily: pd.DataFrame,
    agg_results: dict[str, CategoryAggregationResult] | None = None,
) -> pd.DataFrame:
    """Aggregate unified district daily table to (date, state) preserving observation semantics."""
    keys = ["date", "state"]
    df = district_daily.copy()
    if "total_operations" not in df.columns:
        df["total_operations"] = (
            df["total_bio"].fillna(0) + df["total_demo"].fillna(0) + df["total_enroll"].fillna(0)
        ).astype("Int64")

    grouped = df.groupby(keys, sort=True, as_index=False).agg(
        bio_age_5_17=("bio_age_5_17", "sum"),
        bio_age_17_=("bio_age_17_", "sum"),
        total_bio=("total_bio", "sum"),
        demo_age_5_17=("demo_age_5_17", "sum"),
        demo_age_17_=("demo_age_17_", "sum"),
        total_demo=("total_demo", "sum"),
        age_0_5=("age_0_5", "sum"),
        age_5_17=("age_5_17", "sum"),
        age_18_greater=("age_18_greater", "sum"),
        total_enroll=("total_enroll", "sum"),
        total_operations=("total_operations", "sum"),
        biometric_observed=("biometric_observed", "any"),
        demographic_observed=("demographic_observed", "any"),
        enrolment_observed=("enrolment_observed", "any"),
        observed_districts=("district", "nunique"),
        active_pincodes=("active_pincodes", "sum"),
        observed_pincodes=("observed_pincodes", "sum"),
        pincode_multi_state_count=("pincode_multi_state_count", "sum"),
    )

    if agg_results is not None:
        pin_metrics = compute_exact_union_pincode_metrics(agg_results, group_cols=keys)
        grouped = grouped.drop(columns=["active_pincodes", "observed_pincodes", "pincode_multi_state_count"]).merge(
            pin_metrics, on=keys, how="left", validate="one_to_one"
        )

    for flag, cols in (
        ("biometric_observed", ("bio_age_5_17", "bio_age_17_", "total_bio")),
        ("demographic_observed", ("demo_age_5_17", "demo_age_17_", "total_demo")),
        ("enrolment_observed", ("age_0_5", "age_5_17", "age_18_greater", "total_enroll")),
    ):
        for col in cols:
            grouped[col] = grouped[col].astype("Int64").where(grouped[flag], other=pd.NA)

    grouped["total_operations"] = grouped["total_operations"].astype("Int64")
    grouped["all_sources_observed"] = (
        grouped["biometric_observed"]
        & grouped["demographic_observed"]
        & grouped["enrolment_observed"]
    )
    grouped["observed_source_count"] = (
        grouped["biometric_observed"].astype(np.int8)
        + grouped["demographic_observed"].astype(np.int8)
        + grouped["enrolment_observed"].astype(np.int8)
    ).astype(np.int8)

    _assert_unique_keys(grouped, keys, "state_daily")
    return grouped


def integrate_national_daily(
    state_daily: pd.DataFrame,
    agg_results: dict[str, CategoryAggregationResult] | None = None,
) -> pd.DataFrame:
    """Aggregate unified state daily table to (date) nationally."""
    grouped = state_daily.groupby(["date"], sort=True, as_index=False).agg(
        bio_age_5_17=("bio_age_5_17", "sum"),
        bio_age_17_=("bio_age_17_", "sum"),
        total_bio=("total_bio", "sum"),
        demo_age_5_17=("demo_age_5_17", "sum"),
        demo_age_17_=("demo_age_17_", "sum"),
        total_demo=("total_demo", "sum"),
        age_0_5=("age_0_5", "sum"),
        age_5_17=("age_5_17", "sum"),
        age_18_greater=("age_18_greater", "sum"),
        total_enroll=("total_enroll", "sum"),
        total_operations=("total_operations", "sum"),
        biometric_observed=("biometric_observed", "any"),
        demographic_observed=("demographic_observed", "any"),
        enrolment_observed=("enrolment_observed", "any"),
        observed_states=("state", "nunique"),
        observed_districts=("observed_districts", "sum"),
        active_pincodes=("active_pincodes", "sum"),
        observed_pincodes=("observed_pincodes", "sum"),
        pincode_multi_state_count=("pincode_multi_state_count", "sum"),
    )

    if agg_results is not None:
        pin_metrics = compute_exact_union_pincode_metrics(agg_results, group_cols=["date"])
        grouped = grouped.drop(columns=["active_pincodes", "observed_pincodes", "pincode_multi_state_count"]).merge(
            pin_metrics, on=["date"], how="left", validate="one_to_one"
        )

    for flag, cols in (
        ("biometric_observed", ("bio_age_5_17", "bio_age_17_", "total_bio")),
        ("demographic_observed", ("demo_age_5_17", "demo_age_17_", "total_demo")),
        ("enrolment_observed", ("age_0_5", "age_5_17", "age_18_greater", "total_enroll")),
    ):
        for col in cols:
            grouped[col] = grouped[col].astype("Int64").where(grouped[flag], other=pd.NA)

    grouped["total_operations"] = grouped["total_operations"].astype("Int64")
    grouped["all_sources_observed"] = (
        grouped["biometric_observed"]
        & grouped["demographic_observed"]
        & grouped["enrolment_observed"]
    )
    grouped["observed_source_count"] = (
        grouped["biometric_observed"].astype(np.int8)
        + grouped["demographic_observed"].astype(np.int8)
        + grouped["enrolment_observed"].astype(np.int8)
    ).astype(np.int8)

    _assert_unique_keys(grouped, ["date"], "national_daily")
    return grouped
