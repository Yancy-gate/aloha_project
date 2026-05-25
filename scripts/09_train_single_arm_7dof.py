"""
附录 B-13：单臂 7DoF 对照实验（题目对题性）

功能: 串联 03 + 05，action_slice=left7（y[:,:7]），输出维 7；X 与划分不变。
用法: python scripts/09_train_single_arm_7dof.py [--arm left7|right7]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Single-arm 7DoF ablation (baseline + coreset B)")
    parser.add_argument(
        "--arm",
        choices=["left7", "right7"],
        default="left7",
        help="left7: y[:, :7]; right7: y[:, 7:14]",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    py = sys.executable
    scripts = root / "scripts"
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    steps = [
        ([py, str(scripts / "03_baseline_model.py"), "--action_slice", args.arm],
         f"Baseline 7DoF ({args.arm})"),
        ([py, str(scripts / "05_coreset_training.py"), "--action_slice", args.arm, "--coresets", "B"],
         f"Coreset B 7DoF ({args.arm})"),
    ]

    print("=" * 70)
    print(f"Single-arm 7DoF experiment: {args.arm}")
    print("=" * 70)

    for cmd, label in steps:
        print(f"\n>>> {label}")
        print(" ".join(cmd))
        rc = subprocess.run(cmd, cwd=str(root), check=False, env=env)
        if rc.returncode != 0:
            raise SystemExit(f"Failed: {label} (exit {rc.returncode})")

    cfg = {"left7": "_left7", "right7": "_right7"}[args.arm]
    print("\n" + "=" * 70)
    print("[OK] Single-arm 7DoF training complete")
    print("=" * 70)
    print(f"  models/baseline{cfg}_model.pth")
    print(f"  models/coreset_B{cfg}_model.pth")
    print(f"  data/pred_baseline{cfg}_test.npy")
    print(f"  data/pred_B{cfg}_test.npy")
    print(f"  logs/baseline{cfg}_metrics.json")
    print(f"  logs/coreset_training_results{cfg}.json")


if __name__ == "__main__":
    main()
