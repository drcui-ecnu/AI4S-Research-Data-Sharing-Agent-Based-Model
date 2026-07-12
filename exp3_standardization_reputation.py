from __future__ import annotations

"""Experiment 3: joint effects of standardization and reputation governance."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, heatmap_panel, init_figure_style, save_publication_figure


def aggregate_results(summary_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    agg = summary_df.groupby(["kappa", "psi"], as_index=False).agg(
        density_mean=("final_density", "mean"),
        clustering_mean=("final_clustering", "mean"),
        cross_role_mean=("final_cross_role_edge_ratio", "mean"),
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        active_mean=("final_active_ratio", "mean"),
    )
    agg.to_csv(out_dir / "exp3_standardization_reputation_summary.csv", index=False, encoding="utf-8-sig")

    # A difference-in-differences contrast reports whether the joint high-high
    # condition exceeds the sum of the two separate high-governance changes.
    low, high = 0.0, 0.8
    lookup = agg.set_index(["kappa", "psi"])
    rows = []
    for metric in ["density_mean", "cross_role_mean", "cumulative_net_utility_mean", "active_mean"]:
        if all((k, p) in lookup.index for k, p in [(low, low), (high, low), (low, high), (high, high)]):
            contrast = (
                lookup.loc[(high, high), metric]
                - lookup.loc[(high, low), metric]
                - lookup.loc[(low, high), metric]
                + lookup.loc[(low, low), metric]
            )
            rows.append({"metric": metric, "high_high_interaction_contrast": float(contrast)})
    pd.DataFrame(rows).to_csv(out_dir / "exp3_interaction_contrasts.csv", index=False, encoding="utf-8-sig")
    return agg


def pivot_metric(agg: pd.DataFrame, metric: str) -> pd.DataFrame:
    return agg.pivot(index="kappa", columns="psi", values=metric).sort_index().sort_index(axis=1)


def make_panel_figure(summary_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    agg = aggregate_results(summary_df, out_dir)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))
    panels = [
        ("density_mean", "Network density", "Density"),
        ("cross_role_mean", "Cross-role edge ratio", "Cross-role ratio"),
        ("cumulative_net_utility_mean", r"Cumulative net utility ($CNU_T$)", "Cumulative utility"),
        ("active_mean", "Final active ratio", "Active ratio"),
    ]
    for ax, (metric, title, cbar_label), label in zip(axes.flat, panels, ["a", "b", "c", "d"]):
        heatmap_panel(
            ax,
            pivot_metric(agg, metric),
            xlabel=r"Reputation governance ($\psi$)",
            ylabel=r"Standardization governance ($\kappa$)",
            title=title,
            cbar_label=cbar_label,
        )
        add_panel_label(ax, label)
    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp3_standardization_reputation_panel")
    plt.close(fig)

    # The clustering coefficient is retained as a supplementary diagnostic heatmap.
    fig_s, ax_s = plt.subplots(figsize=(5.8, 4.8))
    heatmap_panel(
        ax_s,
        pivot_metric(agg, "clustering_mean"),
        xlabel=r"Reputation governance ($\psi$)",
        ylabel=r"Standardization governance ($\kappa$)",
        title="Clustering coefficient",
        cbar_label="Clustering",
    )
    fig_s.tight_layout()
    save_publication_figure(fig_s, out_dir, "fig_exp3_clustering_supplementary")
    plt.close(fig_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: standardization × reputation")
    parser.add_argument("--out_dir", type=str, default="results_exp3")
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
    grid = [0.00, 0.20, 0.40, 0.60, 0.80] if not args.quick else [0.00, 0.80]
    scenarios = [(f"kappa_{k:.2f}_psi_{p:.2f}", {"kappa": k, "psi": p}) for k in grid for p in grid]
    _, summary_df = run_experiment_grid(base_cfg, scenarios, out_dir)
    make_panel_figure(summary_df, out_dir)
    print(f"[OK] Experiment 3 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
