"""Phase 2 report generation: reconciliation, duplicate, geography, and quarantine summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def write_phase2_reports(
    output_dir: Path,
    category_results: dict[str, dict[str, Any]],
    duplicate_rows: list[dict[str, Any]],
    geography_mapping_rows: list[dict[str, Any]],
    pincode_conflict_rows: list[dict[str, Any]],
    quarantine_rows: list[dict[str, Any]],
) -> None:
    """Write all Phase 2 CSV and Markdown audit reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Duplicate summary CSV
    dup_df = pd.DataFrame(duplicate_rows)
    dup_df.to_csv(output_dir / "phase2_duplicate_summary.csv", index=False)

    # 2. Geography mapping summary CSV (aliases + multi-state pincode audit)
    geo_df = pd.DataFrame(geography_mapping_rows)
    geo_df.to_csv(output_dir / "phase2_geography_mapping_summary.csv", index=False)

    # 3. Quarantine summary CSV
    quar_df = pd.DataFrame(quarantine_rows)
    if quar_df.empty:
        quar_df = pd.DataFrame(
            columns=["category", "quarantine_reason", "triggering_rule", "row_count", "pct_of_category_raw"]
        )
    quar_df.to_csv(output_dir / "phase2_quarantine_summary.csv", index=False)

    # 4. Main Phase 2 Cleaning & Reconciliation Markdown report
    lines: list[str] = [
        "# Phase 2 Cleaning & Standardisation Report — UIDAI Intelligence Platform",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Before / After Row Reconciliation",
        "",
        "| Category | Original Rows | Exact Duplicates Removed | Quarantined Rows | Cleaned Rows Retained | Accounted Total | Equation Balanced |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    tot_orig = 0
    tot_dups = 0
    tot_quar = 0
    tot_clean = 0

    for cat in ("biometric", "demographic", "enrolment"):
        res = category_results[cat]
        orig = res["original_rows"]
        dups = res["exact_duplicates_removed"]
        quar = res["quarantined_rows"]
        clean = res["cleaned_rows"]
        accounted = dups + quar + clean
        balanced = orig == accounted
        tot_orig += orig
        tot_dups += dups
        tot_quar += quar
        tot_clean += clean
        lines.append(
            f"| {cat} | {orig:,} | {dups:,} | {quar:,} | {clean:,} | {accounted:,} | `{balanced}` |"
        )

    tot_accounted = tot_dups + tot_quar + tot_clean
    lines.append(
        f"| **Total** | **{tot_orig:,}** | **{tot_dups:,}** | **{tot_quar:,}** | **{tot_clean:,}** | "
        f"**{tot_accounted:,}** | **`{tot_orig == tot_accounted}`** |"
    )

    lines.extend([
        "",
        "## 2. Exact Duplicate Removal & Post-Standardisation Key Collisions",
        "",
        "| Category | Within-File Dups | Cross-File Dups | Total Exact Dups Removed | Post-Standardisation Key Collisions `(date, state, district, pincode)` |",
        "|---|---:|---:|---:|---:|",
    ])
    for cat in ("biometric", "demographic", "enrolment"):
        res = category_results[cat]
        lines.append(
            f"| {cat} | {res['within_file_duplicates']:,} | {res['cross_file_duplicates']:,} | "
            f"{res['exact_duplicates_removed']:,} | {res['post_standardization_key_collisions']:,} |"
        )

    lines.extend([
        "",
        "> **Note on Key Collisions:** Post-standardisation key collisions arise when two previously distinct "
        "raw geographic variants (e.g., `Orissa` vs. `Odisha` or `Bangalore` vs. `Bengaluru`) on the same date "
        "and pincode map to the same canonical `(date, state, district, pincode)` key with differing counts. "
        "Per Phase 2 policy, these records are **not** silently dropped; they are preserved for explicit aggregation "
        "decisions in Phase 3.",
        "",
        "## 3. Quarantine Breakdown by Reason",
        "",
        "| Category | Quarantine Reason | Triggering Rule | Rows |",
        "|---|---|---|---:|",
    ])
    if quar_df.empty:
        lines.append("| (none) | - | - | 0 |")
    else:
        for row in quar_df.itertuples(index=False):
            lines.append(
                f"| {row.category} | `{row.quarantine_reason}` | `{row.triggering_rule}` | {int(row.row_count):,} |"
            )

    lines.extend([
        "",
        "## 4. Geographic & Pincode Standardisation Summary",
        "",
        "| Category | Unique Raw States -> Clean States | Unique Raw Districts -> Clean Districts | Multi-State Pincodes Retained (Border/Split) | Non-Adjacent Pincode Conflicts Quarantined | Extreme Count Rows Flagged (`>=10,000`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cat in ("biometric", "demographic", "enrolment"):
        res = category_results[cat]
        lines.append(
            f"| {cat} | {res['raw_unique_states']} -> {res['clean_unique_states']} | "
            f"{res['raw_unique_districts']} -> {res['clean_unique_districts']} | "
            f"{res['allowed_multistate_pincodes']:,} | {res['quarantined_pincode_conflicts']:,} | "
            f"{res['extreme_value_rows_flagged']:,} |"
        )

    if pincode_conflict_rows:
        non_adj = [r for r in pincode_conflict_rows if r["classification"] != "allowed_border_or_reorganization_overlap"]
        lines.extend([
            "",
            f"### Non-Adjacent Pincode-State Conflicts Detected ({len(non_adj)} pincode-category occurrences)",
            "",
        ])
        for item in non_adj[:20]:
            lines.append(
                f"- `{item['category']}` pincode `{item['pincode']}`: `{item['state_distribution']}` "
                f"-> quarantined state(s): `{item['quarantined_states']}`"
            )

    lines.extend([
        "",
        "## 5. Verification Checks",
        "",
        "| Category | Zero Duplicates Remaining | Valid Parsed Dates | Non-Negative Operational Counts | Parquet Reopenable |",
        "|---|---|---|---|---|",
    ])
    for cat in ("biometric", "demographic", "enrolment"):
        v = category_results[cat]["verification"]
        lines.append(
            f"| {cat} | `{v['zero_exact_duplicates']}` | `{v['all_dates_valid']}` | "
            f"`{v['all_counts_non_negative']}` | `{v['parquet_reopenable']}` |"
        )

    lines.append("")
    (output_dir / "phase2_cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")
