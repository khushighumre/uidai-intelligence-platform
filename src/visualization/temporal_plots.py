"""Temporal and reporting-cadence visualizations (without zero-filling missing dates)."""

from __future__ import annotations

from pathlib import Path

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


def generate_temporal_plots(
    figures_dir: Path,
    national_df: pd.DataFrame,
    monthly_cov_df: pd.DataFrame,
    weekday_dense_df: pd.DataFrame,
) -> list[str]:
    """Generate monthly coverage and reporting cadence charts preserving August 2025 gap."""
    saved: list[str] = []

    # 6. Monthly reporting coverage chart (explicitly showing Aug 2025 = 0 reporting dates)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    x = np.arange(len(monthly_cov_df))
    w = 0.25
    ax.bar(x - w, monthly_cov_df["biometric_reporting_dates"], width=w, label="Biometric", color="#1f77b4")
    ax.bar(x, monthly_cov_df["demographic_reporting_dates"], width=w, label="Demographic", color="#ff7f0e")
    ax.bar(x + w, monthly_cov_df["enrolment_reporting_dates"], width=w, label="Enrolment", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly_cov_df["year_month"], rotation=30, ha="right")
    ax.set_ylabel("Observed Reporting Dates in Month")
    ax.set_title("Monthly Reporting Coverage by Category (Mar–Dec 2025)\nNote: 2025-08 has 0 reporting dates across all sources")
    aug_idx = monthly_cov_df.index[monthly_cov_df["year_month"] == "2025-08"].tolist()
    if aug_idx:
        ax.annotate("No reporting\n(0 dates)", xy=(aug_idx[0], 0.5), xytext=(aug_idx[0], 10),
                    ha="center", arrowprops={"arrowstyle": "->", "color": "crimson"}, color="crimson", fontsize=9, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved.append(_save_fig(fig, figures_dir / "06_monthly_reporting_coverage.png"))

    # 7. Reporting cadence visualization: plot observed dates ONLY (no zero-fill on missing dates)
    all_cal = pd.DataFrame({"date": pd.date_range(national_df["date"].min(), national_df["date"].max(), freq="D")})
    cal_nat = all_cal.merge(national_df[["date", "total_bio", "total_demo", "total_enroll"]], on="date", how="left")

    fig, ax = plt.subplots(figsize=(12, 5))
    for col, label, color in (
        ("total_bio", "Biometric Updates", "#1f77b4"),
        ("total_demo", "Demographic Updates", "#ff7f0e"),
        ("total_enroll", "New Enrolments", "#2ca02c"),
    ):
        obs = cal_nat[cal_nat[col].notna()]
        ax.scatter(obs["date"], obs[col].astype(float) / 1e6, s=16, alpha=0.85, label=f"{label} (n={len(obs)} dates)", color=color)

    ax.axvspan(pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31"), color="crimson", alpha=0.1, label="August 2025 (0 reporting dates)")
    ax.set_ylabel("Daily Operational Events (Millions)")
    ax.set_xlabel("Observed Reporting Date (Unobserved Dates Left Blank)")
    ax.set_title("National Reporting Cadence & Daily Volume on Observed Dates (Mar–Jul Sparse vs. Sep–Dec Dense)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)
    saved.append(_save_fig(fig, figures_dir / "07_reporting_cadence_observed_dates.png"))

    # 8. Weekday median operational volume in Sep-Dec dense period
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#4c78a8" if not w else "#e45756" for w in weekday_dense_df["is_weekend"]]
    bars = ax.bar(weekday_dense_df["day_name"], weekday_dense_df["median_daily_operations"] / 1e3, color=colors, edgecolor="black", linewidth=0.6)
    for b, cnt in zip(bars, weekday_dense_df["observed_dates"]):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 10, f"n={cnt}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("Median Daily Total Operations (Thousands)")
    ax.set_title("Weekday Median Operational Events — Dense Sep–Dec 2025 Period Only\n(Blue = Weekday, Red = Weekend; Mar–Jul sparse snapshots excluded)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    saved.append(_save_fig(fig, figures_dir / "08_sep_dec_weekday_pattern.png"))

    return saved
