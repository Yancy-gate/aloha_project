"""
附录 B-17：14 维逐维 Test MSE 对比图

输入: logs/test_metrics_with_mse.json（methods.*.per_dim_mse）
输出: results/per_dim_mse_methods.png
用法: python scripts/11_plot_per_dim_mse.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import COLORS, apply_plot_style, save_figure

apply_plot_style()

METHOD_ORDER = ["Baseline", "A", "B", "C"]


def main():
    path = Path("logs/test_metrics_with_mse.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    methods = data["methods"]

    dims = len(methods["Baseline"]["per_dim_mse"])
    x = np.arange(dims)
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 4))
    for i, name in enumerate(METHOD_ORDER):
        per = np.array(methods[name]["per_dim_mse"], dtype=float)
        offset = (i - 1.5) * width
        ax.bar(x + offset, per, width=width, label=name, color=COLORS[i], alpha=0.85, edgecolor="black", linewidth=0.3)

    ax.set_xlabel("Action dimension (0-13)")
    ax.set_ylabel("Per-dimension MSE")
    ax.set_title("Per-dimension MSE comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(dims)])
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    out = Path("results/per_dim_mse_methods.png")
    save_figure(fig, out)
    plt.close()
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
