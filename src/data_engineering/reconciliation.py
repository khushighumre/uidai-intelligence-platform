"""Automated reconciliation checks across source, aggregated, and unified tables."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .aggregation import CATEGORY_SPECS, CategoryAggregationResult


def reconcile_category_aggregation(res: CategoryAggregationResult) -> list[dict[str, Any]]:
    """Verify exact conservation of every operational column across all 4 grains."""
    spec = res.spec
    cols_to_check = [*spec.op_columns, spec.total_column]
    records: list[dict[str, Any]] = []

    for col in cols_to_check:
        src_val = int(res.source_sums[col])
        pin_val = int(res.pincode_daily[col].sum())
        dist_val = int(res.district_daily[col].sum())
        state_val = int(res.state_daily[col].sum())
        nat_val = int(res.national_daily[col].sum())
        all_equal = (src_val == pin_val == dist_val == state_val == nat_val)

        records.append(
            {
                "scope": f"category_{res.category}",
                "metric": col,
                "source_total": src_val,
                "pincode_total": pin_val,
                "district_total": dist_val,
                "state_total": state_val,
                "national_total": nat_val,
                "all_grains_reconciled": all_equal,
            }
        )
        if not all_equal:
            raise AssertionError(
                f"Reconciliation mismatch for {res.category}.{col}: "
                f"src={src_val}, pin={pin_val}, dist={dist_val}, state={state_val}, nat={nat_val}"
            )
    return records


def reconcile_unified_tables(
    agg_results: dict[str, CategoryAggregationResult],
    district_daily: pd.DataFrame,
    state_daily: pd.DataFrame,
    national_daily: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Verify unified feature store tables reconcile identically with source category totals."""
    records: list[dict[str, Any]] = []

    for cat, spec in CATEGORY_SPECS.items():
        src_res = agg_results[cat]
        for col in (*spec.op_columns, spec.total_column):
            src_val = int(src_res.source_sums[col])
            dist_val = int(district_daily[col].dropna().sum())
            state_val = int(state_daily[col].dropna().sum())
            nat_val = int(national_daily[col].dropna().sum())
            reconciled = (src_val == dist_val == state_val == nat_val)
            records.append(
                {
                    "scope": "unified_feature_store",
                    "metric": col,
                    "source_total": src_val,
                    "pincode_total": int(src_res.pincode_daily[col].sum()),
                    "district_total": dist_val,
                    "state_total": state_val,
                    "national_total": nat_val,
                    "all_grains_reconciled": reconciled,
                }
            )
            if not reconciled:
                raise AssertionError(
                    f"Unified reconciliation mismatch for {col}: "
                    f"src={src_val}, dist={dist_val}, state={state_val}, nat={nat_val}"
                )

    # Reconcile total_operations across district, state, national
    dist_ops = int(district_daily["total_operations"].sum())
    state_ops = int(state_daily["total_operations"].sum())
    nat_ops = int(national_daily["total_operations"].sum())
    expected_ops = sum(agg_results[c].source_sums[CATEGORY_SPECS[c].total_column] for c in CATEGORY_SPECS)
    ops_ok = (expected_ops == dist_ops == state_ops == nat_ops)
    records.append(
        {
            "scope": "unified_feature_store",
            "metric": "total_operations",
            "source_total": int(expected_ops),
            "pincode_total": int(expected_ops),
            "district_total": dist_ops,
            "state_total": state_ops,
            "national_total": nat_ops,
            "all_grains_reconciled": ops_ok,
        }
    )
    if not ops_ok:
        raise AssertionError(
            f"total_operations mismatch: expected={expected_ops}, dist={dist_ops}, state={state_ops}, nat={nat_ops}"
        )
    return records
