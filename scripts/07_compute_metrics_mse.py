"""
附录 B-11：测试集指标计算（MSE / MAE / R²）

功能: 读取 pred_*_test.npy 与 test_actions.npy，计算整体与逐维指标；打印 B vs Baseline 相对变化。
输入: data/test_actions*.npy, data/pred_*_test.npy
输出: logs/test_metrics_with_mse.json, logs/model_comparison_table_with_mse.csv
用法: python scripts/07_compute_metrics_mse.py [--suffix _left7]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compute_metrics(y_true, y_pred):
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - sse / (sst + 1e-12)

    per_dim_mse = np.mean(err ** 2, axis=0).tolist()
    per_dim_mae = np.mean(np.abs(err), axis=0).tolist()
    per_dim_r2 = []
    for d in range(y_true.shape[1]):
        sse_d = np.sum((y_true[:, d] - y_pred[:, d]) ** 2)
        sst_d = np.sum((y_true[:, d] - np.mean(y_true[:, d])) ** 2)
        per_dim_r2.append(float(1.0 - sse_d / (sst_d + 1e-12)))

    return {
        "mse": mse,
        "mae": mae,
        "r2": float(r2),
        "per_dim_mse": per_dim_mse,
        "per_dim_mae": per_dim_mae,
        "per_dim_r2": per_dim_r2,
    }


def _train_pool_frame_count():
    """训练帧池大小（14000），用于 frame retention，勿用全数据集 20000 作分母。"""
    npz_path = Path("data/split_masks_or_indices.npz")
    if not npz_path.exists():
        return 14000
    data = np.load(npz_path)
    return len(data["train_frame_indices"])


def load_training_meta(suffix=""):
    """从 coreset / baseline / rand1400 日志补充样本数；保留率按训练帧池重算。"""
    pool = _train_pool_frame_count()
    meta = {}

    coreset_path = Path(f"logs/coreset_training_results{suffix}.json")
    if coreset_path.exists():
        with open(coreset_path, encoding="utf-8") as f:
            raw = json.load(f)
        mapping = {
            "A": "coreset_A",
            "B": "coreset_B",
            "C": "coreset_C",
        }
        for label, key in mapping.items():
            if key in raw:
                n = raw[key].get("coreset_size")
                meta[label] = {
                    "n_samples": n,
                    "retention_ratio": (n / pool) if n is not None and pool else raw[key].get("coreset_ratio"),
                }

    bl_path = Path(f"logs/baseline{suffix}_metrics.json")
    if bl_path.exists():
        with open(bl_path, encoding="utf-8") as f:
            bl = json.load(f)
        meta["Baseline"] = {
            "n_samples": bl.get("n_train"),
            "retention_ratio": bl.get("n_train", 0) / pool if pool else None,
        }

    rand_path = Path(f"logs/rand1400{suffix}_metrics.json")
    if rand_path.exists():
        with open(rand_path, encoding="utf-8") as f:
            rd = json.load(f)
        meta["Rand1400"] = {
            "n_samples": rd.get("n_train"),
            "retention_ratio": rd.get("retention_ratio"),
        }
    return meta


def main(suffix=""):
    data_dir = Path("data")
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    y_test = np.load(data_dir / f"test_actions{suffix}.npy")

    methods = {
        "A": data_dir / f"pred_A{suffix}_test.npy",
        "B": data_dir / f"pred_B{suffix}_test.npy",
        "C": data_dir / f"pred_C{suffix}_test.npy",
    }
    baseline_path = data_dir / f"pred_baseline{suffix}_test.npy"
    if baseline_path.exists():
        methods["Baseline"] = baseline_path
    rand_path = data_dir / f"pred_rand1400{suffix}_test.npy"
    if rand_path.exists():
        methods["Rand1400"] = rand_path

    report = {"n_test_frames": int(len(y_test)), "methods": {}}
    rows = []
    meta = load_training_meta(suffix)

    for name, pred_path in methods.items():
        if not pred_path.exists():
            continue
        y_pred = np.load(pred_path)
        if y_pred.shape != y_test.shape:
            raise ValueError(f"{name}: pred {y_pred.shape} != true {y_test.shape}")
        m = compute_metrics(y_test, y_pred)
        report["methods"][name] = m

        row = {
            "method": name,
            "test_mse": m["mse"],
            "test_mae": m["mae"],
            "test_r2": m["r2"],
        }
        if name in meta:
            row["n_samples"] = meta[name]["n_samples"]
            row["retention_ratio"] = meta[name]["retention_ratio"]
        rows.append(row)

    out_json = logs_dir / f"test_metrics_with_mse{suffix}.json"
    out_csv = logs_dir / f"model_comparison_table_with_mse{suffix}.csv"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame(rows).sort_values("method")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig", float_format="%.6f")

    print(f"[OK] wrote {out_json}")
    print(f"[OK] wrote {out_csv}")
    print(df.to_string(index=False))

    methods = report["methods"]
    if "Baseline" in methods and "B" in methods:
        bl_mae = methods["Baseline"]["mae"]
        b_mae = methods["B"]["mae"]
        bl_mse = methods["Baseline"]["mse"]
        b_mse = methods["B"]["mse"]
        print(f"B vs Baseline MAE change: {(b_mae - bl_mae) / bl_mae:.4f} ({100 * (b_mae - bl_mae) / bl_mae:.2f}%)")
        print(f"B vs Baseline MSE change: {(b_mse - bl_mse) / bl_mse:.4f} ({100 * (b_mse - bl_mse) / bl_mse:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suffix",
        default="",
        help='Filename suffix, e.g. "_left7" for single-arm outputs',
    )
    args = parser.parse_args()
    main(suffix=args.suffix)
