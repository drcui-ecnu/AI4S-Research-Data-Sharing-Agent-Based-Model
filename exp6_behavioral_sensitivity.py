from __future__ import annotations

"""Experiment 6: grouped and one-at-a-time coefficient sensitivity."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai4s_sim_core import JOURNAL_PALETTE, beautify_axes, ensure_dir, make_baseline_config, run_experiment_grid
from plotting_utils import add_panel_label, bar_with_error, init_figure_style, save_publication_figure

GROUPS = {
    "state": ["a0", "a1", "a2", "a3", "a4", "b0", "b1", "b2", "b3", "b4", "b5", "c0", "c1", "c2", "c3", "c4", "c5"],
    "tie": ["phi0", "phi1", "phi2", "phi3", "phi4", "phi5", "phi6", "delta0", "delta1", "delta2", "delta3", "delta4", "delta5"],
    "cost": ["governance_base_cost", "cost_xi", "cost_mu", "cost_lam", "cost_kappa", "cost_psi", "incentive_budget_per_active"],
    "reputation": ["tau_R", "alpha_g", "alpha_h", "alpha_o"],
}

# Central coefficients selected for OAT analysis. All coefficients are still
# reported in behavioral_coefficients.csv.

# Publication labels used in the one-at-a-time sensitivity figure.
# Code-facing names remain in the CSV outputs for reproducibility, while the
# figure uses the mathematical notation adopted in the manuscript.
OAT_SYMBOL_LABELS = {
    "a0": r"$a_0$",
    "a1": r"$a_1$",
    "a4": r"$a_4$",
    "b0": r"$b_0$",
    "b1": r"$b_1$",
    "b2": r"$b_2$",
    "b3": r"$b_3$",
    "c0": r"$c_0$",
    "c1": r"$c_1$",
    "phi0": r"$\phi_0$",
    "phi1": r"$\phi_1$",
    "phi5": r"$\phi_5$",
    "delta0": r"$\delta_0$",
    "delta1": r"$\delta_1$",
    "delta5": r"$\delta_5$",
    "tau_R": r"$\tau_R$",
    "eta_xi": r"$\eta_{\xi}$",
    "governance_base_cost": r"$C_0$",
    "cost_xi": r"$C_{\xi}$",
    "cost_kappa": r"$C_{\kappa}$",
    "cost_psi": r"$C_{\psi}$",
}

OAT_PARAMETERS = [
    "a0", "a1", "a4", "b0", "b1", "b2", "b3", "c0", "c1",
    "phi0", "phi1", "phi5", "delta0", "delta1", "delta5",
    "tau_R", "eta_xi", "governance_base_cost", "cost_xi", "cost_kappa", "cost_psi",
]


def scaled_updates(cfg, names: list[str], factor: float) -> dict:
    return {name: getattr(cfg, name) * factor for name in names}


def build_group_scenarios(base_cfg, quick: bool) -> list[tuple[str, dict]]:
    scenarios = [("baseline", {})]
    for group, names in GROUPS.items():
        for factor in ([0.80, 1.20] if not quick else [0.80, 1.20]):
            scenarios.append((f"group_{group}_{factor:.2f}", scaled_updates(base_cfg, names, factor)))
    return scenarios


def build_oat_scenarios(base_cfg, quick: bool) -> list[tuple[str, dict]]:
    params = OAT_PARAMETERS[:4] if quick else OAT_PARAMETERS
    return [(f"oat_{name}_{factor:.2f}", {name: getattr(base_cfg, name) * factor}) for name in params for factor in (0.80, 1.20)]


def summarize(summary_df: pd.DataFrame, out_file: Path) -> pd.DataFrame:
    agg = summary_df.groupby("scenario", as_index=False).agg(
        cumulative_net_utility_mean=("cumulative_net_utility", "mean"),
        cumulative_net_utility_sd=("cumulative_net_utility", "std"),
        final_active_ratio_mean=("final_active_ratio", "mean"),
        final_active_ratio_sd=("final_active_ratio", "std"),
        final_theil_mean=("final_theil", "mean"),
        mean_dormant_ratio_mean=("mean_dormant_ratio", "mean"),
        provider_gap_mean=("mean_provider_fair_gap", "mean"),
    )
    agg.to_csv(out_file, index=False, encoding="utf-8-sig")
    return agg


def make_group_figure(agg: pd.DataFrame, out_dir: Path) -> None:
    init_figure_style()
    order = ["baseline"] + [f"group_{g}_{f:.2f}" for g in GROUPS for f in (0.80, 1.20)]
    available = set(agg["scenario"])
    agg = agg.set_index("scenario").loc[[x for x in order if x in available]].reset_index()
    labels = [x.replace("group_", "").replace("_", "\n") for x in agg["scenario"]]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    panels = [
        ("cumulative_net_utility_mean", "cumulative_net_utility_sd", r"Cumulative net utility ($CNU_T$)"),
        ("final_active_ratio_mean", "final_active_ratio_sd", "Final active ratio"),
        ("final_theil_mean", None, "Final Theil index"),
        ("mean_dormant_ratio_mean", None, "Mean dormant ratio"),
    ]
    colors = [JOURNAL_PALETTE["gray"]] + [JOURNAL_PALETTE["blue"], JOURNAL_PALETTE["blue"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["teal"], JOURNAL_PALETTE["orange"], JOURNAL_PALETTE["orange"], JOURNAL_PALETTE["purple"], JOURNAL_PALETTE["purple"]]
    for ax, (mean_col, sd_col, ylabel), label in zip(axes.flat, panels, ["a", "b", "c", "d"]):
        bar_with_error(ax, labels, agg[mean_col], agg[sd_col] if sd_col else None, colors=colors[:len(agg)])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=18)
        beautify_axes(ax)
        add_panel_label(ax, label)
    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    save_publication_figure(fig, out_dir, "fig_exp6_grouped_sensitivity_panel")
    plt.close(fig)


def make_oat_figure(oat_agg: pd.DataFrame, baseline_cnu: float, out_dir: Path) -> None:
    if oat_agg.empty:
        return
    tmp = oat_agg.copy()
    extracted = tmp["scenario"].str.extract(r"^oat_(.+)_(0\.80|1\.20)$")
    tmp["parameter"] = extracted[0]
    tmp["factor"] = extracted[1].astype(float)
    pivot = tmp.pivot(index="parameter", columns="factor", values="cumulative_net_utility_mean")
    for factor in (0.8, 1.2):
        if factor not in pivot.columns:
            pivot[factor] = np.nan
    pivot["impact"] = np.maximum((pivot[0.8] - baseline_cnu).abs(), (pivot[1.2] - baseline_cnu).abs())
    pivot = pivot.sort_values("impact", ascending=True)

    export = pivot.reset_index().rename(columns={"parameter": "code_name"})
    export.insert(1, "manuscript_symbol", export["code_name"].map(OAT_SYMBOL_LABELS).fillna(export["code_name"]))
    export.to_csv(out_dir / "exp6_oat_tornado_data.csv", index=False, encoding="utf-8-sig")

    init_figure_style()
    fig, ax = plt.subplots(figsize=(8.2, max(5.5, 0.30 * len(pivot))))
    y = np.arange(len(pivot))
    ax.barh(y - 0.18, pivot[0.8] - baseline_cnu, height=0.34, label="80% of baseline", color=JOURNAL_PALETTE["teal"])
    ax.barh(y + 0.18, pivot[1.2] - baseline_cnu, height=0.34, label="120% of baseline", color=JOURNAL_PALETTE["orange"])
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([OAT_SYMBOL_LABELS.get(name, name) for name in pivot.index])
    ax.set_xlabel(r"Change in $CNU_T$ from baseline")
    ax.set_ylabel("Model parameter")
    ax.legend(loc="best")
    beautify_axes(ax)
    fig.tight_layout()
    save_publication_figure(fig, out_dir, "fig_exp6_oat_sensitivity_tornado")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: coefficient sensitivity")
    parser.add_argument("--out_dir", type=str, default="results_exp6")
    parser.add_argument("--n_nodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--oat_reps", type=int, default=10)
    parser.add_argument("--topology", type=str, default="ws", choices=["ws", "ba", "er"])
    parser.add_argument("--seed", type=int, default=20250317)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.n_nodes, args.steps, args.reps, args.oat_reps = min(args.n_nodes, 40), min(args.steps, 8), min(args.reps, 1), 1

    out_dir = ensure_dir(Path(args.out_dir))
    base_cfg = make_baseline_config(n_nodes=args.n_nodes, steps=args.steps, reps=args.reps, topology=args.topology, master_seed=args.seed)
    _, group_summary = run_experiment_grid(base_cfg, build_group_scenarios(base_cfg, args.quick), out_dir / "grouped")
    group_agg = summarize(group_summary, out_dir / "exp6_grouped_sensitivity_summary.csv")
    make_group_figure(group_agg, out_dir)

    oat_cfg = make_baseline_config(**{**base_cfg.__dict__, "reps": args.oat_reps})
    _, oat_summary = run_experiment_grid(oat_cfg, build_oat_scenarios(oat_cfg, args.quick), out_dir / "oat")
    oat_agg = summarize(oat_summary, out_dir / "exp6_oat_sensitivity_summary.csv")
    baseline_cnu = float(group_agg.loc[group_agg["scenario"] == "baseline", "cumulative_net_utility_mean"].iloc[0])
    make_oat_figure(oat_agg, baseline_cnu, out_dir)
    print(f"[OK] Experiment 6 finished: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
