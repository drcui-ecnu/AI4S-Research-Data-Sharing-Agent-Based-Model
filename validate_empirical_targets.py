from __future__ import annotations

"""Compare simulated baseline patterns with user-supplied empirical targets.

This utility does not invent empirical evidence. It requires a populated target
CSV derived from platform logs, repository records, survey evidence, or an
expert-elicitation study.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_METRICS = {
    "final_active_ratio": lambda df: float(df["final_active_ratio"].mean()),
    "mean_dormant_ratio": lambda df: float(df["mean_dormant_ratio"].mean()),
    "final_theil": lambda df: float(df["final_theil"].mean()),
    "final_cross_role_edge_ratio": lambda df: float(df["final_cross_role_edge_ratio"].mean()),
    "cumulative_net_utility_per_actor": lambda df: float((df["cumulative_net_utility"] / df["n_nodes"]).mean()) if "n_nodes" in df else np.nan,
}

TEMPLATE_ROWS = [
    {"metric": "final_active_ratio", "target_value": "", "target_sd": "", "weight": 1.0, "source": "", "notes": ""},
    {"metric": "mean_dormant_ratio", "target_value": "", "target_sd": "", "weight": 1.0, "source": "", "notes": ""},
    {"metric": "final_theil", "target_value": "", "target_sd": "", "weight": 1.0, "source": "", "notes": ""},
    {"metric": "final_cross_role_edge_ratio", "target_value": "", "target_sd": "", "weight": 1.0, "source": "", "notes": ""},
]


def generate_template(path: Path) -> None:
    pd.DataFrame(TEMPLATE_ROWS).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate simulation against empirical targets")
    parser.add_argument("--simulation_summary", type=Path)
    parser.add_argument("--targets_csv", type=Path)
    parser.add_argument("--out_dir", type=Path, default=Path("empirical_validation"))
    parser.add_argument("--generate_template", type=Path)
    args = parser.parse_args()

    if args.generate_template:
        generate_template(args.generate_template)
        print(f"[OK] Template written to {args.generate_template}")
        return
    if not args.simulation_summary or not args.targets_csv:
        parser.error("Provide --simulation_summary and --targets_csv, or use --generate_template.")

    sim = pd.read_csv(args.simulation_summary)
    targets = pd.read_csv(args.targets_csv)
    targets["target_value"] = pd.to_numeric(targets["target_value"], errors="coerce")
    targets["target_sd"] = pd.to_numeric(targets["target_sd"], errors="coerce")
    targets["weight"] = pd.to_numeric(targets["weight"], errors="coerce").fillna(1.0)
    targets = targets.dropna(subset=["target_value"])
    if targets.empty:
        raise SystemExit("No populated empirical target values were found. No validation claim can be made.")

    rows = []
    for _, row in targets.iterrows():
        metric = row["metric"]
        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported metric: {metric}")
        simulated = SUPPORTED_METRICS[metric](sim)
        target = float(row["target_value"])
        sd = float(row["target_sd"]) if pd.notna(row["target_sd"]) and row["target_sd"] > 0 else np.nan
        standardized_error = (simulated - target) / sd if np.isfinite(sd) else np.nan
        relative_error = (simulated - target) / abs(target) if abs(target) > 1e-12 else np.nan
        rows.append({**row.to_dict(), "simulated_value": simulated, "absolute_error": abs(simulated-target), "relative_error": relative_error, "standardized_error": standardized_error})

    comparison = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.out_dir / "empirical_target_comparison.csv", index=False, encoding="utf-8-sig")
    valid_z = comparison["standardized_error"].dropna()
    weighted_mae = float(np.average(comparison["absolute_error"], weights=comparison["weight"]))
    report = {
        "weighted_mean_absolute_error": weighted_mae,
        "standardized_rmse": float(np.sqrt(np.mean(valid_z**2))) if len(valid_z) else None,
        "n_targets": int(len(comparison)),
        "interpretation": "Descriptive pattern validation only; causal or predictive validity requires stronger empirical design.",
    }
    (args.out_dir / "empirical_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
