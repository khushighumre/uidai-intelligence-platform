"""Geographic coverage heatmap (states x months, no fabricated coordinates)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_geographic_plots(
    figures_dir: Path,
    state_month_cov: pd.DataFrame,
) -> list[str]:
    """Generate observed reporting coverage heatmap across all 36 states/UTs and 10 months."""
    saved: list[str] = []

    fig, ax = plt.subplots(figsize=(11, 10))
    sns.heatmap(
        state_month_cov,
        annot=True,
        fmt="d",
        cmap="YlGn",
        linewidths=0.3,
        linecolor="#dddddd",
        cbar_kws={"label": "Observed Reporting Dates in Month"},
        ax=ax,
    )
    ax.set_title(
        "Observed Reporting Coverage Heatmap by State/UT and Month (2025-03 to 2025-12)\n"
        "All 36 States/UTs — Note 2025-08 = 0 observed dates everywhere"
    )
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Canonical State / Union Territory")
    saved.append(_save_fig(fig, figures_dir / "11_observed_reporting_coverage_heatmap.png"))

    return saved
