from __future__ import annotations

"""Run all manuscript experiments with one shared baseline configuration."""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "exp1_tds_capability.py",
    "exp2_fairness_compensation.py",
    "exp3_standardization_reputation.py",
    "exp4_lifecycle_governance.py",
    "exp5_robustness_checks.py",
    "exp6_behavioral_sensitivity.py",
    "exp7_value_function_checks.py",
    "exp8_targeted_incentive.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all AI4S simulation experiments")
    parser.add_argument("--out_root", type=str, default="results_all_v3")
    parser.add_argument("--n_nodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20250317)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip_baseline_audit", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent

    for script in SCRIPTS:
        exp_name = script.replace(".py", "")
        out_dir = out_root / exp_name
        cmd = [
            sys.executable,
            str(here / script),
            "--out_dir", str(out_dir),
            "--n_nodes", str(args.n_nodes),
            "--steps", str(args.steps),
            "--reps", str(args.reps),
            "--seed", str(args.seed),
        ]
        if args.quick:
            cmd.append("--quick")
        print("[RUN]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    if not args.skip_baseline_audit:
        cmd = [sys.executable, str(here / "audit_baseline_consistency.py"), str(out_root)]
        print("[AUDIT]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    print(f"[OK] All experiments finished: {out_root.resolve()}")


if __name__ == "__main__":
    main()
