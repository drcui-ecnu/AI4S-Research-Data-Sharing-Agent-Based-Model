from __future__ import annotations

"""Reusable plotting helpers for AI4S simulation figures.

The functions in this module are intentionally lightweight. They keep all
experiment scripts visually consistent while preserving full control over the
statistics plotted in each panel.
"""

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, apply_journal_style, beautify_axes


def init_figure_style() -> None:
    """Apply a clean, publication-oriented style."""
    apply_journal_style()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_publication_figure(fig, out_dir: Path, stem: str, dpi: int = 300) -> None:
    """Save each figure as PNG and PDF for manuscript and editing use."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=dpi)


def line_with_band(
    ax,
    x: Sequence[float],
    y: Sequence[float],
    sd: Sequence[float] | None = None,
    *,
    color: str = JOURNAL_PALETTE["blue"],
    label: str | None = None,
    marker: str | None = "o",
    linewidth: float = 2.0,
    alpha: float = 0.14,
) -> None:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    ax.plot(x_arr, y_arr, marker=marker, markersize=4.5, linewidth=linewidth, color=color, label=label)
    if sd is not None:
        sd_arr = np.nan_to_num(np.asarray(sd, dtype=float), nan=0.0)
        ax.fill_between(x_arr, y_arr - sd_arr, y_arr + sd_arr, color=color, alpha=alpha, linewidth=0)


def plot_time_curve(
    ax,
    data: pd.DataFrame,
    scenario_col: str,
    value_col: str,
    selected_values: Sequence,
    *,
    label_fmt: str,
    colors: Sequence[str] | None = None,
    with_band: bool = True,
) -> None:
    if colors is None:
        colors = [
            JOURNAL_PALETTE["gray"],
            JOURNAL_PALETTE["gold"],
            JOURNAL_PALETTE["blue"],
            JOURNAL_PALETTE["teal"],
            JOURNAL_PALETTE["purple"],
        ]
    grouped = (
        data[data[scenario_col].isin(selected_values)]
        .groupby([scenario_col, "t"], as_index=False)
        .agg(mean=(value_col, "mean"), sd=(value_col, "std"))
    )
    for value, color in zip(selected_values, colors):
        tmp = grouped[grouped[scenario_col] == value].sort_values("t")
        if tmp.empty:
            continue
        line_with_band(
            ax,
            tmp["t"],
            tmp["mean"],
            tmp["sd"] if with_band else None,
            color=color,
            label=label_fmt.format(value),
            marker=None,
            linewidth=2.0,
            alpha=0.10,
        )


def bar_with_error(
    ax,
    labels: Sequence[str],
    mean: Sequence[float],
    sd: Sequence[float] | None = None,
    *,
    colors: Sequence[str] | None = None,
) -> None:
    if colors is None:
        base = [JOURNAL_PALETTE["gray"], JOURNAL_PALETTE["orange"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["red"], JOURNAL_PALETTE["blue"]]
        colors = base[: len(labels)]
    kwargs = {}
    if sd is not None:
        kwargs["yerr"] = np.nan_to_num(np.asarray(sd, dtype=float), nan=0.0)
        kwargs["error_kw"] = {"elinewidth": 0.9, "capsize": 3, "capthick": 0.9}
    ax.bar(labels, mean, color=colors, width=0.68, edgecolor="none", **kwargs)


def heatmap_panel(
    ax,
    pivot_df: pd.DataFrame,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    cbar_label: str,
    cmap: str = "cividis",
):
    im = ax.imshow(pivot_df.values, aspect="auto", origin="lower", cmap=cmap)
    ax.set_xticks(range(len(pivot_df.columns)))
    ax.set_xticklabels([f"{float(c):.2f}" for c in pivot_df.columns], rotation=0)
    ax.set_yticks(range(len(pivot_df.index)))
    ax.set_yticklabels([f"{float(i):.2f}" for i in pivot_df.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    beautify_axes(ax, use_grid=False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.set_label(cbar_label)
    return im
