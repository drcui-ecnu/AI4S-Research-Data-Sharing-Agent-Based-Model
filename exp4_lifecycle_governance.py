from __future__ import annotations

"""Experiment 4: lifecycle strategies and governance-cost erosion."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ai4s_sim_core import (
    JOURNAL_PALETTE,
    MODEL_VERSION,
    SYMBOL_MAP,
    beautify_axes,
    ensure_dir,
    make_baseline_config,
    run_single_replication_with_schedule,
    save_parameter_tables,
)
from plotting_utils import add_panel_label, bar_with_error, init_figure_style, line_with_band, save_publication_figure

POLICIES = ["baseline_static", "early_incentive", "late_embeddedness", "adaptive", "high_intensity"]
DISPLAY_NAMES = {
    "baseline_static": "Static baseline",
    "early_incentive": "Early incentive",
    "late_embeddedness": "Late embeddedness",
    "adaptive": "Adaptive governance",
    "high_intensity": "High-intensity governance",
}
POLICY_COLORS = {
    "baseline_static": JOURNAL_PALETTE["gray"],
    "early_incentive": JOURNAL_PALETTE["orange"],
    "late_embeddedness": JOURNAL_PALETTE["teal"],
    "adaptive": JOURNAL_PALETTE["blue"],
    "high_intensity": JOURNAL_PALETTE["red"],
}


def _engine_policy_name(policy: str) -> str:
    return "late_reputation_standard" if policy == "late_embeddedness" else policy


def run_policy_scenarios(base_cfg, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel_frames, summary_rows = [], []
    for policy in POLICIES:
        for rep in range(base_cfg.reps):
            panel_df, summary = run_single_replication_with_schedule(base_cfg, policy_name=_engine_policy_name(policy), rep=rep)
            panel_df["policy"] = policy
            panel_df["rep"] = rep
            panel_frames.append(panel_df)
            row = asdict(summary)
            row["policy"] = policy
            summary_rows.append(row)
    panel_all = pd.concat(panel_frames, ignore_index=True)
    summary_all = pd.DataFrame(summary_rows)
    panel_all.to_csv(out_dir / "exp4_policy_panel.csv", index=False, encoding="utf-8-sig")
    summary_all.to_csv(out_dir / "exp4_policy_summary.csv", index=False, encoding="utf-8-sig")
    return panel_all, summary_all


def run_cost_curve(base_cfg, out_dir: Path) -> pd.DataFrame:
    rows = []
    scales = [0.60, 1.00, 1.40] if base_cfg.n_nodes <= 50 and base_cfg.steps <= 8 else [0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00]
    for s_c in scales:
        cfg = make_baseline_config(**{**asdict(base_cfg), "governance_cost_scale": s_c})
        for rep in range(base_cfg.reps):
            _, summary = run_single_replication_with_schedule(cfg, policy_name="adaptive", rep=rep)
            rows.append(
                {
                    "governance_cost_multiplier": s_c,
                    "policy": "adaptive",
                    "rep": rep,
                    "cumulative_net_utility": summary.cumulative_net_utility,
                    "final_active_ratio": summary.final_active_ratio,
                    "final_theil": summary.final_theil,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp4_governance_cost_erosion_summary.csv", index=False, encoding="utf-8-sig")
    return df


def write_metadata(base_cfg, out_dir: Path) -> None:
    save_parameter_tables(out_dir, base_cfg)
    meta = {
        "model_version": MODEL_VERSION,
        "symbol_map": SYMBOL_MAP,
        "base_config": asdict(base_cfg),
        "policies": POLICIES,
        "cost_curve_policy": "adaptive",
        "interpretation": "The cost curve tests governance-cost erosion, not a prespecified sign-reversal boundary.",
    }
    (out_dir / "experiment_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def make_panel_figure(policy_panel: pd.DataFrame, policy_summary: pd.DataFrame, cost_df: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))

    ax = axes[0, 0]
    active_curve = policy_panel.groupby(["policy", "t"], as_index=False).agg(mean=("active_ratio", "mean"), sd=("active_ratio", "std"))
    for policy in POLICIES:
        tmp = active_curve[active_curve["policy"] == policy].sort_values("t")
        line_with_band(ax, tmp["t"], tmp["mean"], tmp["sd"], color=POLICY_COLORS[policy], label=DISPLAY_NAMES[policy], marker=None, alpha=0.07)
    ax.set_xlabel("Time")
    ax.set_ylabel("Active ratio")
    beautify_axes(ax)
    add_panel_label(ax, "a")

    ax = axes[0, 1]
    utility_curve = policy_panel.groupby(["policy", "t"], as_index=False).agg(mean=("net_utility", "mean"), sd=("net_utility", "std"))
    for policy in POLICIES:
        tmp = utility_curve[utility_curve["policy"] == policy].sort_values("t")
        line_with_band(ax, tmp["t"], tmp["mean"], tmp["sd"], color=POLICY_COLORS[policy], label=DISPLAY_NAMES[policy], marker=None, alpha=0.07)
    ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Period net utility ($NU_t$)")
    beautify_axes(ax)
    add_panel_label(ax, "b")

    ax = axes[1, 0]
    agg = policy_summary.groupby("policy", as_index=False).agg(mean=("cumulative_net_utility", "mean"), sd=("cumulative_net_utility", "std"))
    agg = agg.set_index("policy").loc[POLICIES].reset_index()
    bar_with_error(ax, [DISPLAY_NAMES[p] for p in agg["policy"]], agg["mean"], agg["sd"], colors=[POLICY_COLORS[p] for p in agg["policy"]])
    ax.set_ylabel(r"Cumulative net utility ($CNU_T$)")
    beautify_axes(ax)
    ax.tick_params(axis="x", rotation=18)
    add_panel_label(ax, "c")

    ax = axes[1, 1]
    cost_agg = cost_df.groupby("governance_cost_multiplier", as_index=False).agg(mean=("cumulative_net_utility", "mean"), sd=("cumulative_net_utility", "std"))
    line_with_band(ax, cost_agg["governance_cost_multiplier"], cost_agg["mean"], cost_agg["sd"], color=JOURNAL_PALETTE["blue"])
    ax.set_xlabel(r"Governance cost multiplier ($s_c$)")
    ax.set_ylabel(r"Adaptive-strategy $CNU_T$")
    beautify_axes(ax)
    add_panel_label(ax, "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp4_lifecycle_governance_panel")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: lifecycle governance")
    parser.add_argument("--out_dir", type=str, default="results_exp4")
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
    write_metadata(base_cfg, out_dir)
    policy_panel, policy_summary = run_policy_scenarios(base_cfg, out_dir)
    cost_df = run_cost_curve(base_cfg, out_dir)
    make_panel_figure(policy_panel, policy_summary, cost_df, out_dir)
    print(f"[OK] Experiment 4 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
