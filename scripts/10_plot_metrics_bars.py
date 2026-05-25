"""
附录 B-16：Test MAE / MSE / R² 柱状图（三张独立图）

输入: logs/model_comparison_table_with_mse.csv
输出: results/metrics_bar_mae.png, metrics_bar_mse.png, metrics_bar_r2.png
用法: python scripts/10_plot_metrics_bars.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import COLORS, apply_plot_style, save_figure

apply_plot_style()

METHOD_ORDER = ["Baseline", "A", "B", "C"]


def plot_bar(df, metric, ylabel, outpath):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = COLORS[: len(df)]
    ax.bar(df["method"].astype(str), df[metric], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Method")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Test {ylabel} comparison")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    save_figure(fig, outpath)
    plt.close()


def main():
    csv_path = Path("logs/model_comparison_table_with_mse.csv")
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(csv_path)
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    df = df.sort_values("method")

    plot_bar(df, "test_mae", "MAE", out_dir / "metrics_bar_mae.png")
    plot_bar(df, "test_mse", "MSE", out_dir / "metrics_bar_mse.png")
    plot_bar(df, "test_r2", "R²", out_dir / "metrics_bar_r2.png")

    print("[OK] wrote results/metrics_bar_mae.png")
    print("[OK] wrote results/metrics_bar_mse.png")
    print("[OK] wrote results/metrics_bar_r2.png")


if __name__ == "__main__":
    main()
