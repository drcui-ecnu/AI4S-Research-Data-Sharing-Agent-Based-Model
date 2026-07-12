from __future__ import annotations

"""Experiment 5: structural robustness checks."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, bar_with_error, init_figure_style, save_publication_figure


def build_scenarios(quick: bool = False) -> list[tuple[str, dict]]:
    if quick:
        return [
            ("topology_ws", {"topology": "ws"}), ("topology_ba", {"topology": "ba"}), ("topology_er", {"topology": "er"}),
            ("scale_30", {"n_nodes": 30}), ("scale_40", {"n_nodes": 40}), ("scale_50", {"n_nodes": 50}),
            ("seed_025", {"seed_share": 0.025}), ("seed_030", {"seed_share": 0.030}), ("seed_050", {"seed_share": 0.050}),
            ("role_balanced", {"role_shares": (0.34, 0.33, 0.33)}),
            ("role_provider_heavy", {"role_shares": (0.45, 0.30, 0.25)}),
            ("role_user_heavy", {"role_shares": (0.25, 0.30, 0.45)}),
        ]
    return [
        ("topology_ws", {"topology": "ws"}), ("topology_ba", {"topology": "ba"}), ("topology_er", {"topology": "er"}),
        ("scale_300", {"n_nodes": 300}), ("scale_500", {"n_nodes": 500}), ("scale_800", {"n_nodes": 800}),
        ("seed_025", {"seed_share": 0.025}), ("seed_030", {"seed_share": 0.030}), ("seed_050", {"seed_share": 0.050}),
        ("role_balanced", {"role_shares": (0.34, 0.33, 0.33)}),
        ("role_provider_heavy", {"role_shares": (0.45, 0.30, 0.25)}),
        ("role_user_heavy", {"role_shares": (0.25, 0.30, 0.45)}),
    ]


def _scenario_n(scenario: str, default_n: int) -> int:
    if scenario.startswith("scale_"):
        return int(scenario.split("_")[1])
    return default_n


def summarize(summary_df: pd.DataFrame, out_dir: Path, baseline_n: int) -> pd.DataFrame:
    rows = []
    for scenario, sub in summary_df.groupby("scenario"):
        n = _scenario_n(scenario, baseline_n)
        rows.append({
            "scenario": scenario,
            "n_nodes": n,
            "mean_final_active_ratio": sub["final_active_ratio"].mean(),
            "sd_final_active_ratio": sub["final_active_ratio"].std(),
            "mean_cumulative_net_utility": sub["cumulative_net_utility"].mean(),
            "sd_cumulative_net_utility": sub["cumulative_net_utility"].std(),
            "mean_per_capita_cumulative_net_utility": (sub["cumulative_net_utility"] / n).mean(),
            "sd_per_capita_cumulative_net_utility": (sub["cumulative_net_utility"] / n).std(),
            "mean_final_theil": sub["final_theil"].mean(),
            "mean_cross_role_edge_ratio": sub["final_cross_role_edge_ratio"].mean(),
        })
    digest = pd.DataFrame(rows)
    digest.to_csv(out_dir / "exp5_robustness_digest.csv", index=False, encoding="utf-8-sig")
    return digest


def make_panel_figure(digest: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))

    ax = axes[0, 0]
    topo = digest[digest["scenario"].str.startswith("topology_")].set_index("scenario").loc[["topology_ws", "topology_ba", "topology_er"]].reset_index()
    bar_with_error(ax, ["WS", "BA", "ER"], topo["mean_cumulative_net_utility"], topo["sd_cumulative_net_utility"], colors=[JOURNAL_PALETTE["blue"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["gold"]])
    ax.set_xlabel("Network topology")
    ax.set_ylabel(r"Cumulative net utility ($CNU_T$)")
    beautify_axes(ax)
    add_panel_label(ax, "a")

    ax = axes[0, 1]
    scale = digest[digest["scenario"].str.startswith("scale_")].sort_values("n_nodes")
    bar_with_error(ax, scale["n_nodes"].astype(str), scale["mean_per_capita_cumulative_net_utility"], scale["sd_per_capita_cumulative_net_utility"], colors=[JOURNAL_PALETTE["gray"], JOURNAL_PALETTE["blue"], JOURNAL_PALETTE["purple"]][:len(scale)])
    ax.set_xlabel("Network size")
    ax.set_ylabel(r"Per-capita cumulative net utility ($CNU_T/N$)")
    beautify_axes(ax)
    add_panel_label(ax, "b")

    ax = axes[1, 0]
    seed = digest[digest["scenario"].str.startswith("seed_")].copy()
    seed["share"] = seed["scenario"].str.extract(r"seed_(\d+)")[0].astype(float) / 1000
    seed = seed.sort_values("share")
    bar_with_error(ax, [f"{x:.3f}" for x in seed["share"]], seed["mean_final_active_ratio"], seed["sd_final_active_ratio"], colors=[JOURNAL_PALETTE["orange"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["blue"]][:len(seed)])
    ax.set_xlabel("Initial active share")
    ax.set_ylabel("Final active ratio")
    beautify_axes(ax)
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    role_order = ["role_balanced", "role_provider_heavy", "role_user_heavy"]
    role = digest[digest["scenario"].isin(role_order)].set_index("scenario").loc[role_order].reset_index()
    bar_with_error(ax, ["Balanced", "Provider-heavy", "User-heavy"], role["mean_cumulative_net_utility"], role["sd_cumulative_net_utility"], colors=[JOURNAL_PALETTE["gray"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["purple"]])
    ax.set_xlabel("Role composition")
    ax.set_ylabel(r"Cumulative net utility ($CNU_T$)")
    beautify_axes(ax)
    ax.tick_params(axis="x", rotation=12)
    add_panel_label(ax, "d")

    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp5_robustness_panel")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: robustness checks")
    parser.add_argument("--out_dir", type=str, default="results_exp5")
    parser.add_argument("--n_nodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20250317)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.n_nodes, args.steps, args.reps = min(args.n_nodes, 40), min(args.steps, 8), min(args.reps, 1)

    out_dir = ensure_dir(Path(args.out_dir))
    base_cfg = make_baseline_config(n_nodes=args.n_nodes, steps=args.steps, reps=args.reps, master_seed=args.seed)
    _, summary_df = run_experiment_grid(base_cfg, build_scenarios(args.quick), out_dir)
    digest = summarize(summary_df, out_dir, base_cfg.n_nodes)
    make_panel_figure(digest, out_dir)
    print(f"[OK] Experiment 5 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
