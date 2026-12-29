"""EDA visualizations: category contribution, distributions, states, districts, and age shares."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_eda_plots(
    figures_dir: Path,
    national_summary: dict[str, Any],
    state_summary_df: pd.DataFrame,
    district_daily_df: pd.DataFrame,
    district_summary_df: pd.DataFrame,
) -> list[str]:
    """Generate core EDA PNG charts and return their file paths."""
    saved: list[str] = []

    # 1. National category contribution chart
    cats = ["Biometric\nUpdates", "Demographic\nUpdates", "New\nEnrolments"]
    vals = [
        national_summary["total_bio"] / 1e6,
        national_summary["total_demo"] / 1e6,
        national_summary["total_enroll"] / 1e6,
    ]
    shares = [
        national_summary["bio_share_of_operations_pct"],
        national_summary["demo_share_of_operations_pct"],
        national_summary["enroll_share_of_operations_pct"],
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(cats, vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], edgecolor="black", linewidth=0.6)
    for bar, v, sh in zip(bars, vals, shares):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{v:.2f}M\n({sh:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Operational Events (Millions)")
    ax.set_title(
        f"National Operational Events by Category (Mar–Dec 2025, n={national_summary['reporting_dates_union']} reporting dates)\n"
        f"Total = {national_summary['total_operations']:,} events (event counts, not unique individuals)",
        fontsize=11,
    )
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved.append(_save_fig(fig, figures_dir / "01_national_category_contribution.png"))

    # 2. Category-wise operational distribution plots (observed district-days, log10 scale)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (col, title, color) in zip(
        axes,
        [
            ("total_bio", "Biometric Updates / District-Day", "#1f77b4"),
            ("total_demo", "Demographic Updates / District-Day", "#ff7f0e"),
            ("total_enroll", "New Enrolments / District-Day", "#2ca02c"),
        ],
    ):
        s = pd.to_numeric(district_daily_df[col], errors="coerce").dropna()
        pos = s[s > 0]
        zeros = int((s == 0).sum())
        ax.hist(np.log10(pos), bins=35, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(np.log10(pos.median()), color="black", linestyle="--", linewidth=1.2, label=f"Median={s.median():.0f}")
        ax.set_title(f"{title}\n(n={len(s):,} obs, zeros={zeros:,})")
        ax.set_xlabel("log10(Operational Events + 0, >0 only)")
        ax.set_ylabel("Observed District-Day Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.suptitle("Observed District-Day Operational Distributions (Unobserved Days Excluded)", fontsize=12, y=1.02)
    saved.append(_save_fig(fig, figures_dir / "02_category_operational_distributions.png"))

    # 3. State-level category comparison chart (Top 15 states by total_operations, stacked)
    top15 = state_summary_df.sort_values("total_operations", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(top15))
    b1 = top15["total_bio"].to_numpy(dtype=float) / 1e6
    b2 = top15["total_demo"].to_numpy(dtype=float) / 1e6
    b3 = top15["total_enroll"].to_numpy(dtype=float) / 1e6
    ax.barh(y, b1, label="Biometric Updates", color="#1f77b4")
    ax.barh(y, b2, left=b1, label="Demographic Updates", color="#ff7f0e")
    ax.barh(y, b3, left=b1 + b2, label="New Enrolments", color="#2ca02c")
    ax.set_yticks(y)
    ax.set_yticklabels(top15["state"], fontsize=9)
    ax.set_xlabel("Cumulative Operational Events (Millions)")
    ax.set_title("Top 15 States/UTs by Total Operational Events (Unadjusted for Population, n=36 states)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    saved.append(_save_fig(fig, figures_dir / "03_state_category_comparison.png"))

    # 4. District-level operational distribution (district summary cumulative totals)
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_data = [
        np.log10(pd.to_numeric(district_summary_df["total_bio_sum"], errors="coerce").dropna().clip(lower=1)),
        np.log10(pd.to_numeric(district_summary_df["total_demo_sum"], errors="coerce").dropna().clip(lower=1)),
        np.log10(pd.to_numeric(district_summary_df["total_enroll_sum"], errors="coerce").dropna().clip(lower=1)),
        np.log10(pd.to_numeric(district_summary_df["total_operations_sum"], errors="coerce").dropna().clip(lower=1)),
    ]
    bp = ax.boxplot(
        plot_data,
        tick_labels=[
            f"Biometric\n(n={len(plot_data[0])})",
            f"Demographic\n(n={len(plot_data[1])})",
            f"Enrolment\n(n={len(plot_data[2])})",
            f"Total Ops\n(n={len(plot_data[3])})",
        ],
        patch_artist=True,
    )
    for patch, c in zip(bp["boxes"], ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_ylabel("log10(Cumulative District Events)")
    ax.set_title("District-Level Cumulative Operational Volume Distributions (Observed Districts)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved.append(_save_fig(fig, figures_dir / "04_district_operational_distribution.png"))

    # 5. Age-composition chart across categories
    age_c = national_summary["age_composition"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    panels = [
        (axes[0], "Biometric Updates\n(Ages 5–17 vs >17)", ["Ages 5–17", "Ages >17"], [age_c["bio_5_17_share_pct"], age_c["bio_17_plus_share_pct"]], ["#4c78a8", "#72b7b2"]),
        (axes[1], "Demographic Updates\n(Ages 5–17 vs >17)", ["Ages 5–17", "Ages >17"], [age_c["demo_5_17_share_pct"], age_c["demo_17_plus_share_pct"]], ["#f58518", "#e45756"]),
        (axes[2], "New Enrolments\n(Ages 0–5, 5–17, >=18)", ["0–5", "5–17", ">=18"], [age_c["enroll_0_5_share_pct"], age_c["enroll_5_17_share_pct"], age_c["enroll_18_plus_share_pct"]], ["#54a24b", "#b279a2", "#9d755d"]),
    ]
    for ax, title, labels, pcts, colors in panels:
        bars = ax.bar(labels, pcts, color=colors, edgecolor="black", linewidth=0.6)
        for b, p in zip(bars, pcts):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{p:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Share of Category Total (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("Category-Specific Age Composition (Separate Category Denominators)", fontsize=12, y=1.03)
    saved.append(_save_fig(fig, figures_dir / "05_age_composition_by_category.png"))

    return saved
