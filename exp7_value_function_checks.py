from __future__ import annotations

"""Experiment 7: alternative value-function checks."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, init_figure_style, save_publication_figure

ROLE_SCENARIOS = {
    "balanced": (0.34, 0.33, 0.33),
    "provider_heavy": (0.45, 0.30, 0.25),
    "user_heavy": (0.25, 0.30, 0.45),
}
VALUE_FUNCTIONS = ["cd", "ces", "additive"]


def build_scenarios(quick: bool) -> list[tuple[str, dict]]:
    vfs = VALUE_FUNCTIONS if not quick else ["cd", "additive"]
    return [(f"{vf}_{role}", {"value_function": vf, "role_shares": shares}) for vf in vfs for role, shares in ROLE_SCENARIOS.items()]


def summarize(summary_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    tmp = summary_df.copy()
    tmp["value_function"] = tmp["scenario"].str.extract(r"^(cd|ces|additive)_")[0]
    tmp["role_composition"] = tmp["scenario"].str.replace(r"^(cd|ces|additive)_", "", regex=True)
    agg = tmp.groupby(["value_function", "role_composition"], as_index=False).agg(
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        cumulative_net_utility_sd=("cumulative_net_utility", "std"),
        final_active_ratio_mean=("final_active_ratio", "mean"),
        final_active_ratio_sd=("final_active_ratio", "std"),
        final_theil_mean=("final_theil", "mean"),
        cross_role_mean=("final_cross_role_edge_ratio", "mean"),
    )
    agg.to_csv(out_dir / "exp7_value_function_role_summary.csv", index=False, encoding="utf-8-sig")
    return agg


def make_panel_figure(summary_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    agg = summarize(summary_df, out_dir)
    role_order = ["balanced", "provider_heavy", "user_heavy"]
    vf_order = [vf for vf in VALUE_FUNCTIONS if vf in set(agg["value_function"])]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    width = 0.23
    x = range(len(role_order))
    colors = {"cd": JOURNAL_PALETTE["blue"], "ces": JOURNAL_PALETTE["teal"], "additive": JOURNAL_PALETTE["orange"]}
    labels = {"cd": "Cobb-Douglas", "ces": "CES", "additive": "Additive"}

    for idx, vf in enumerate(vf_order):
        sub = agg[agg["value_function"] == vf].set_index("role_composition").reindex(role_order)
        pos = [p + (idx - (len(vf_order)-1)/2) * width for p in x]
        axes[0].bar(pos, sub["cumulative_net_utility_mean"], yerr=sub["cumulative_net_utility_sd"].fillna(0), width=width, label=labels[vf], color=colors[vf], capsize=3)
        axes[1].bar(pos, sub["final_active_ratio_mean"], yerr=sub["final_active_ratio_sd"].fillna(0), width=width, label=labels[vf], color=colors[vf], capsize=3)

    for ax, ylabel, label in [(axes[0], r"Cumulative net utility ($CNU_T$)", "a"), (axes[1], "Final active ratio", "b")]:
        ax.set_xticks(list(x))
        ax.set_xticklabels(["Balanced", "Provider-heavy", "User-heavy"])
        ax.set_ylabel(ylabel)
        beautify_axes(ax)
        add_panel_label(ax, label)
    axes[0].axhline(0, color="#555555", linewidth=0.9, linestyle="--")
    axes[0].legend(loc="best")
    fig.tight_layout(w_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp7_value_function_checks_panel")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7: alternative value functions")
    parser.add_argument("--out_dir", type=str, default="results_exp7")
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
    _, summary_df = run_experiment_grid(base_cfg, build_scenarios(args.quick), out_dir)
    make_panel_figure(summary_df, out_dir)
    print(f"[OK] Experiment 7 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
