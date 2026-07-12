from __future__ import annotations

"""Experiment 8: targeted incentive intensity (λ).

The experiment scans targeted incentive intensity independently and reports
changes in participation, cross-role connectivity, and cumulative net utility.
The incentive pool is included in system governance expenditure and distributed
according to active actors' bridging scores.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, init_figure_style, line_with_band, plot_time_curve, save_publication_figure


def aggregate(panel_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    agg = summary_df.groupby("lam", as_index=False).agg(
        final_active_ratio_mean=("final_active_ratio", "mean"),
        final_active_ratio_sd=("final_active_ratio", "std"),
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        cumulative_net_utility_sd=("cumulative_net_utility", "std"),
        cross_role_ratio_mean=("final_cross_role_edge_ratio", "mean"),
        cross_role_ratio_sd=("final_cross_role_edge_ratio", "std"),
    )
    agg.to_csv(out_dir / "exp8_targeted_incentive_summary.csv", index=False, encoding="utf-8-sig")
    return agg


def make_figure(panel_df: pd.DataFrame, summary_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    agg = aggregate(panel_df, summary_df, out_dir)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))

    line_with_band(axes[0,0], agg["lam"], agg["final_active_ratio_mean"], agg["final_active_ratio_sd"], color=JOURNAL_PALETTE["blue"])
    axes[0,0].set_xlabel(r"Targeted incentive intensity ($\lambda$)")
    axes[0,0].set_ylabel("Final active ratio")

    line_with_band(axes[0,1], agg["lam"], agg["cumulative_net_utility_mean"], agg["cumulative_net_utility_sd"], color=JOURNAL_PALETTE["teal"])
    axes[0,1].set_xlabel(r"Targeted incentive intensity ($\lambda$)")
    axes[0,1].set_ylabel(r"Cumulative net utility ($CNU_T$)")

    line_with_band(axes[1,0], agg["lam"], agg["cross_role_ratio_mean"], agg["cross_role_ratio_sd"], color=JOURNAL_PALETTE["orange"])
    axes[1,0].set_xlabel(r"Targeted incentive intensity ($\lambda$)")
    axes[1,0].set_ylabel("Final cross-role edge ratio")

    plot_time_curve(axes[1,1], panel_df, "lam", "active_ratio", [0.00, 0.20, 0.60], label_fmt=r"$\lambda$ = {:.2f}")
    axes[1,1].set_xlabel("Time")
    axes[1,1].set_ylabel("Active ratio")
    axes[1,1].legend(loc="best")

    for ax, label in zip(axes.flat, ["a", "b", "c", "d"]):
        beautify_axes(ax)
        add_panel_label(ax, label)
    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp8_targeted_incentive_panel")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 8: targeted incentives")
    parser.add_argument("--out_dir", type=str, default="results_exp8")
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
    lam_grid = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    scenarios = [(f"lambda_{lam:.2f}", {"lam": lam}) for lam in lam_grid]
    panel_df, summary_df = run_experiment_grid(base_cfg, scenarios, out_dir)
    make_figure(panel_df, summary_df, out_dir)
    print(f"[OK] Experiment 8 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
