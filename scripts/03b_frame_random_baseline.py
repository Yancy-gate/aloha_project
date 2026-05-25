"""
帧级随机 baseline：从 train 帧池（14000）中随机抽取 1400 帧训练 MLP。

与 episode-level baseline（4 episodes / 1600 frames）对照，用于回答：
「若同样从训练池抽 1400 帧，随机抽帧 vs 核心集选择」的差异。

输出:
  - data/rand1400_train_frame_indices.npy
  - models/rand1400_model.pth
  - data/pred_rand1400_test.npy
  - logs/rand1400_metrics.json
用法: python scripts/03b_frame_random_baseline.py [--action_slice full|left7|right7]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from episode_split_utils import load_episode_split_indices
from model_utils import build_mlp, resolve_action_slice, resolve_device, slice_actions

# 复用 03 的训练/评估逻辑
from importlib import import_module

_baseline = import_module("03_baseline_model")
ALOHADataset = _baseline.ALOHADataset
train_baseline_model = _baseline.train_baseline_model
evaluate_model = _baseline.evaluate_model
plot_training_curves = _baseline.plot_training_curves
plot_error_distribution = _baseline.plot_error_distribution

CORESET_RATIO = 0.1
RANDOM_SEED = 42


def sample_random_train_frames(train_frame_indices, ratio=CORESET_RATIO, seed=RANDOM_SEED):
    target_size = max(1, int(round(ratio * len(train_frame_indices))))
    rng = np.random.default_rng(seed)
    if len(train_frame_indices) <= target_size:
        return np.sort(train_frame_indices.astype(np.int64))
    chosen = rng.choice(train_frame_indices, size=target_size, replace=False)
    return np.sort(chosen.astype(np.int64))


def main(action_slice="full"):
    cfg = resolve_action_slice(action_slice)
    suffix = cfg["suffix"]
    output_dim = cfg["output_dim"]
    tag = "rand1400"

    print("=" * 70)
    print(f"Frame-level random baseline ({tag}, action_slice={action_slice})")
    print("=" * 70)

    device = resolve_device()
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    print("\n[1/5] 加载数据...")
    dataset = ALOHADataset(
        "data/features/features.npy", "data/features/actions.npy", action_slice=action_slice
    )
    split_indices = load_episode_split_indices()
    train_pool = split_indices["train"]
    train_frame_idx = sample_random_train_frames(train_pool)

    np.save(f"data/{tag}{suffix}_train_frame_indices.npy", train_frame_idx)
    print(f"[OK] 随机抽取 {len(train_frame_idx)} / {len(train_pool)} train frames (seed={RANDOM_SEED})")

    train_dataset = Subset(dataset, train_frame_idx.tolist())
    val_dataset = Subset(dataset, split_indices["val"].tolist())
    test_dataset = Subset(dataset, split_indices["test"].tolist())

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print("\n[2/5] 训练模型...")
    model, train_losses, val_losses = train_baseline_model(
        train_loader, val_loader, epochs=100, lr=1e-3, device=device, output_dim=output_dim
    )

    print("\n[3/5] 评估模型...")
    eval_results = evaluate_model(model, test_loader, device=device)
    print(f"[OK] Test MSE: {eval_results['mse']:.6f}, MAE: {eval_results['mae']:.6f}, R2: {eval_results['r2']:.6f}")

    np.save(f"data/pred_{tag}{suffix}_test.npy", eval_results["predictions"])
    torch.save(model.state_dict(), f"models/{tag}{suffix}_model.pth")

    metrics = {
        "action_slice": action_slice,
        "output_dim": output_dim,
        "split_type": "episode_level",
        "baseline_sampling": "random 10% frames from train pool",
        "n_train": len(train_frame_idx),
        "train_pool_frames": len(train_pool),
        "retention_ratio": len(train_frame_idx) / len(train_pool),
        "random_seed": RANDOM_SEED,
        "test_mse": float(eval_results["mse"]),
        "test_mae": float(eval_results["mae"]),
        "test_rmse": float(eval_results["rmse"]),
        "r2_score": float(eval_results["r2"]),
        "mae_per_dimension": eval_results["mae_per_dim"].tolist(),
    }
    metrics_path = f"logs/{tag}{suffix}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] metrics: {metrics_path}")

    print("\n[4/5] 可视化...")
    plot_training_curves(
        train_losses, val_losses, save_path=f"results/{tag}{suffix}_training_curve.png"
    )
    plot_error_distribution(
        eval_results, save_path=f"results/{tag}{suffix}_error_distribution.png"
    )

    print("\n" + "=" * 70)
    print(f"[OK] Frame-random baseline done ({len(train_frame_idx)} frames)")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action_slice",
        choices=["full", "left7", "right7"],
        default="full",
    )
    args = parser.parse_args()
    main(action_slice=args.action_slice)
