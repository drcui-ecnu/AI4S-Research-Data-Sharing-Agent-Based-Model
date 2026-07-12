from __future__ import annotations

"""Experiment 2: risk compensation and distributive adjustment."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, init_figure_style, line_with_band, plot_time_curve, save_publication_figure


def aggregate_results(panel_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    final_panel = panel_df[panel_df["t"] == panel_df["t"].max()]
    dormant_agg = final_panel.groupby("mu", as_index=False).agg(
        final_dormant_ratio_mean=("dormant_ratio", "mean"),
        final_dormant_ratio_sd=("dormant_ratio", "std"),
    )
    summary_agg = summary_df.groupby("mu", as_index=False).agg(
        provider_gap_mean=("mean_provider_fair_gap", "mean"),
        provider_gap_sd=("mean_provider_fair_gap", "std"),
        theil_mean=("final_theil", "mean"),
        theil_sd=("final_theil", "std"),
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        cumulative_net_utility_sd=("cumulative_net_utility", "std"),
    )
    agg = summary_agg.merge(dormant_agg, on="mu", how="left")
    agg.to_csv(out_dir / "exp2_fairness_compensation_summary.csv", index=False, encoding="utf-8-sig")
    return agg


def make_panel_figure(panel_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    agg = aggregate_results(panel_df, summary_df, out_dir)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))

    ax = axes[0, 0]
    line_with_band(ax, agg["mu"], agg["provider_gap_mean"], agg["provider_gap_sd"], color=JOURNAL_PALETTE["orange"])
    ax.set_xlabel(r"Risk compensation intensity ($\mu$)")
    ax.set_ylabel("Mean provider fairness gap")
    beautify_axes(ax)
    add_panel_label(ax, "a")

    ax = axes[0, 1]
    line_with_band(ax, agg["mu"], agg["theil_mean"], agg["theil_sd"], color=JOURNAL_PALETTE["teal"])
    ax.set_xlabel(r"Risk compensation intensity ($\mu$)")
    ax.set_ylabel("Final Theil index")
    beautify_axes(ax)
    add_panel_label(ax, "b")

    ax = axes[1, 0]
    line_with_band(ax, agg["mu"], agg["final_dormant_ratio_mean"], agg["final_dormant_ratio_sd"], color=JOURNAL_PALETTE["purple"])
    ax.set_xlabel(r"Risk compensation intensity ($\mu$)")
    ax.set_ylabel("Final dormant ratio")
    beautify_axes(ax)
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    line_with_band(
        ax,
        agg["mu"],
        agg["cumulative_net_utility_mean"],
        agg["cumulative_net_utility_sd"],
        color=JOURNAL_PALETTE["blue"],
    )
    ax.set_xlabel(r"Risk compensation intensity ($\mu$)")
    ax.set_ylabel(r"Cumulative net utility ($CNU_T$)")
    beautify_axes(ax)
    add_panel_label(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp2_fairness_compensation_panel")
    plt.close(fig)

    # Dormancy trajectories are retained as a supplementary diagnostic figure.
    fig_s, ax_s = plt.subplots(figsize=(5.6, 4.0))
    selected = [0.00, 0.25, 0.60]
    plot_time_curve(ax_s, panel_df, "mu", "dormant_ratio", selected, label_fmt=r"$\mu$ = {:.2f}")
    ax_s.set_xlabel("Time")
    ax_s.set_ylabel("Dormant ratio")
    beautify_axes(ax_s)
    ax_s.legend(loc="best", frameon=False)
    fig_s.tight_layout()
    save_publication_figure(fig_s, out_dir, "fig_exp2_dormant_trajectory_supplementary")
    plt.close(fig_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: risk compensation")
    parser.add_argument("--out_dir", type=str, default="results_exp2")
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
    mu_grid = [0.00, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    scenarios = [(f"mu_{mu:.2f}", {"mu": mu}) for mu in mu_grid]
    panel_df, summary_df = run_experiment_grid(base_cfg, scenarios, out_dir)
    make_panel_figure(panel_df, summary_df, out_dir)
    print(f"[OK] Experiment 2 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
