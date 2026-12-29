"""Statistical correlation and outlier visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_statistical_plots(
    figures_dir: Path,
    district_summary_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
) -> list[str]:
    """Generate correlation heatmap and outlier distribution visualizations."""
    saved: list[str] = []

    # 9. Category Spearman correlation heatmap (between-district on >=20-day districts)
    cov20 = district_summary_df[
        (district_summary_df["biometric_observed_days"] >= 20)
        & (district_summary_df["demographic_observed_days"] >= 20)
        & (district_summary_df["enrolment_observed_days"] >= 20)
    ][["bio_daily_mean", "demo_daily_mean", "enroll_daily_mean", "active_pincodes", "active_reporting_days"]].dropna()

    corr_mat = cov20.corr(method="spearman")
    corr_mat.index = ["Bio Mean", "Demo Mean", "Enroll Mean", "Active Pincodes", "Reporting Days"]
    corr_mat.columns = ["Bio Mean", "Demo Mean", "Enroll Mean", "Active Pincodes", "Reporting Days"]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr_mat, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, square=True, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set_title(f"Between-District Spearman Rank Correlations\n(Comparable districts with >=20 observed days in all 3 sources, n={len(cov20)})")
    saved.append(_save_fig(fig, figures_dir / "09_category_correlation_heatmap.png"))

    # 10. Outlier distribution plot (Sep-Dec >=20-day district mean daily volumes + MAD threshold)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (metric, title, color) in zip(
        axes,
        [
            ("sep_dec_bio_mean", "Biometric Daily Mean", "#1f77b4"),
            ("sep_dec_demo_mean", "Demographic Daily Mean", "#ff7f0e"),
            ("sep_dec_enroll_mean", "Enrolment Daily Mean", "#2ca02c"),
        ],
    ):
        sub_mad = outlier_df[(outlier_df["metric"] == metric) & (outlier_df["detection_method"] == "MAD_modified_z_gt_3.5")]
        sub_iqr = outlier_df[(outlier_df["metric"] == metric) & (outlier_df["detection_method"] == "IQR_1.5x")]
        if not sub_iqr.empty:
            thresh_iqr = float(sub_iqr["threshold"].iloc[0])
            med_v = float(sub_iqr["reference_median"].iloc[0])
            vals = sub_iqr["observed_value"].to_numpy(dtype=float)
            ax.scatter(np.arange(len(vals)), np.sort(vals)[::-1], color=color, s=22, alpha=0.8, label=f"IQR outliers (n={len(vals)})")
            ax.axhline(thresh_iqr, color="orange", linestyle="--", linewidth=1.1, label=f"IQR 1.5x={thresh_iqr:,.0f}")
            if not sub_mad.empty:
                thresh_mad = float(sub_mad["threshold"].iloc[0])
                ax.axhline(thresh_mad, color="crimson", linestyle=":", linewidth=1.3, label=f"MAD |MZ|>3.5={thresh_mad:,.0f}")
            ax.set_title(f"{title}\n(Ref median={med_v:,.0f}, MAD flags={len(sub_mad)})")
            ax.set_xlabel("Ranked Outlier District Index")
            ax.set_ylabel("Mean Daily Events (Sep–Dec)")
            ax.legend(fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.35)
    fig.suptitle("Descriptive Statistical Outliers in Comparable Sep–Dec Districts (>=20 Observed Days)", fontsize=12, y=1.02)
    saved.append(_save_fig(fig, figures_dir / "10_outlier_distribution_plots.png"))

    return saved
