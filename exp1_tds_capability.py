from __future__ import annotations

"""Experiment 1: trusted data space capability and sustained performance."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, init_figure_style, line_with_band, plot_time_curve, save_publication_figure


def aggregate_results(summary_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    agg = summary_df.groupby("xi", as_index=False).agg(
        final_active_ratio_mean=("final_active_ratio", "mean"),
        final_active_ratio_sd=("final_active_ratio", "std"),
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        cumulative_net_utility_sd=("cumulative_net_utility", "std"),
        peak_active_ratio_mean=("peak_active_ratio", "mean"),
        time_to_20pct_active_mean=("time_to_20pct_active", "mean"),
    )
    agg.to_csv(out_dir / "exp1_tds_capability_summary.csv", index=False, encoding="utf-8-sig")
    return agg


def make_panel_figure(panel_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    agg = aggregate_results(summary_df, out_dir)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))
    ax = axes[0, 0]
    line_with_band(ax, agg["xi"], agg["final_active_ratio_mean"], agg["final_active_ratio_sd"], color=JOURNAL_PALETTE["blue"])
    ax.set_xlabel(r"Trusted data space capability ($\xi$)")
    ax.set_ylabel("Final active ratio")
    beautify_axes(ax)
    add_panel_label(ax, "a")

    ax = axes[0, 1]
    line_with_band(ax, agg["xi"], agg["cumulative_net_utility_mean"], agg["cumulative_net_utility_sd"], color=JOURNAL_PALETTE["teal"])
    ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_xlabel(r"Trusted data space capability ($\xi$)")
    ax.set_ylabel(r"Cumulative net utility ($CNU_T$)")
    beautify_axes(ax)
    add_panel_label(ax, "b")

    selected = [0.20, 0.60, 0.90]
    ax = axes[1, 0]
    plot_time_curve(ax, panel_df, "xi", "active_ratio", selected, label_fmt=r"$\xi$ = {:.2f}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Active ratio")
    beautify_axes(ax)
    ax.legend(loc="best")
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    plot_time_curve(ax, panel_df, "xi", "net_utility", selected, label_fmt=r"$\xi$ = {:.2f}")
    ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Period net utility ($NU_t$)")
    beautify_axes(ax)
    ax.legend(loc="best")
    add_panel_label(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp1_tds_capability_panel")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: trusted data space capability")
    parser.add_argument("--out_dir", type=str, default="results_exp1")
    parser.add_argument("--n_nodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--topology", type=str, default="ws", choices=["ws", "ba", "er"])
    parser.add_argument("--seed", type=int, default=20250317)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.n_nodes, args.steps, args.reps = min(args.n_nodes, 40), min(args.steps, 8), min(args.reps, 1)

    out_dir = ensure_dir(Path(args.out_dir))
    base_cfg = make_baseline_config(n_nodes=args.n_nodes, steps=args.steps, reps=args.reps, topology=args.topology, master_seed=args.seed)
    xi_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    scenarios = [(f"xi_{xi:.2f}", {"xi": xi}) for xi in xi_grid]
    panel_df, summary_df = run_experiment_grid(base_cfg, scenarios, out_dir)
    make_panel_figure(panel_df, summary_df, out_dir)
    print(f"[OK] Experiment 1 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
