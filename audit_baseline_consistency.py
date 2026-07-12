from __future__ import annotations

"""Audit baseline-equivalent scenarios across experiment outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_SELECTORS = {
    "exp1_tds_capability": ("summary_results.csv", lambda df: df[np.isclose(df["xi"], 0.60)]),
    "exp2_fairness_compensation": ("summary_results.csv", lambda df: df[np.isclose(df["mu"], 0.25)]),
    "exp4_lifecycle_governance": ("exp4_policy_summary.csv", lambda df: df[df["policy"] == "baseline_static"]),
    "exp5_robustness_checks": ("summary_results.csv", lambda df: df[df["scenario"].isin(["topology_ws", "scale_500", "seed_030", "role_balanced"])]),
    "exp6_behavioral_sensitivity/grouped": ("summary_results.csv", lambda df: df[df["scenario"] == "baseline"]),
    "exp7_value_function_checks": ("summary_results.csv", lambda df: df[df["scenario"] == "cd_balanced"]),
    "exp8_targeted_incentive": ("summary_results.csv", lambda df: df[np.isclose(df["lam"], 0.20)]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit baseline consistency")
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()

    rows = []
    missing = []
    for folder, (filename, selector) in BASELINE_SELECTORS.items():
        path = args.results_root / folder / filename
        if not path.exists():
            missing.append(str(path))
            continue
        df = pd.read_csv(path)
        chosen = selector(df)
        if chosen.empty:
            missing.append(f"No baseline row in {path}")
            continue
        if folder == "exp5_robustness_checks":
            for scenario, sub in chosen.groupby("scenario"):
                rows.append({"source": f"{folder}:{scenario}", "mean_CNU_T": sub["cumulative_net_utility"].mean(), "mean_AR_T": sub["final_active_ratio"].mean(), "mean_TI_T": sub["final_theil"].mean()})
        else:
            rows.append({"source": folder, "mean_CNU_T": chosen["cumulative_net_utility"].mean(), "mean_AR_T": chosen["final_active_ratio"].mean(), "mean_TI_T": chosen["final_theil"].mean()})

    report = pd.DataFrame(rows)
    if report.empty:
        raise SystemExit("No comparable baseline outputs found.")
    for metric in ["mean_CNU_T", "mean_AR_T", "mean_TI_T"]:
        report[f"delta_{metric}"] = report[metric] - report[metric].iloc[0]
    report.to_csv(args.results_root / "baseline_consistency_audit.csv", index=False, encoding="utf-8-sig")

    max_abs = float(report[[c for c in report.columns if c.startswith("delta_")]].abs().to_numpy().max())
    payload = {"pass": max_abs <= args.tolerance, "tolerance": args.tolerance, "max_absolute_difference": max_abs, "missing": missing}
    (args.results_root / "baseline_consistency_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(report.to_string(index=False))
    if missing:
        print("[WARN] Missing outputs:")
        for item in missing:
            print(" -", item)
    if not payload["pass"]:
        raise SystemExit(f"Baseline inconsistency detected: max difference={max_abs}")
    print("[OK] Baseline-equivalent results are consistent.")


if __name__ == "__main__":
    main()
