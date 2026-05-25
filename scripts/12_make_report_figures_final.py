"""
附录 B-18：终稿组图（results_final/）

功能: 从 CSV/JSON 生成 fig01~fig07（综合指标、B 相对提升、逐维 MSE/MAE、样本效率等）。
输入: logs/model_comparison_table_with_mse.csv, logs/test_metrics_with_mse.json
输出: results_final/fig01_overall_metrics_panel.png 等
用法: python scripts/12_make_report_figures_final.py
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Global style
# =========================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


METHOD_ORDER = ["Baseline", "Rand1400", "A", "B", "C"]
METHOD_COLORS = {
    "Baseline": "#4C78A8",
    "Rand1400": "#9D755D",
    "A": "#F58518",
    "B": "#54A24B",
    "C": "#E45756",
}
METHOD_LABELS = {
    "Baseline": "Baseline\n(ep)",
    "Rand1400": "Rand1400\n(frame)",
    "A": "A",
    "B": "B",
    "C": "C",
}
HIGHLIGHT_METHODS = {"B", "Rand1400"}


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def load_overall_metrics(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    present = [m for m in METHOD_ORDER if m in df["method"].values]
    df["method"] = pd.Categorical(df["method"], categories=present, ordered=True)
    df = df.sort_values("method").reset_index(drop=True)
    df["method_label"] = df["method"].astype(str).map(
        lambda m: METHOD_LABELS.get(m, m)
    )
    return df


def load_json_metrics(json_path):
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))

    # 兼容你之前的格式：methods 可能是 dict，也可能是被 json.dumps 后的字符串
    methods = raw.get("methods", raw)
    if isinstance(methods, str):
        methods = json.loads(methods)

    return methods


def add_value_labels(ax, fmt="{:.4f}", y_offset_ratio=0.01):
    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * y_offset_ratio
    for p in ax.patches:
        h = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _highlight_bars(bars, methods):
    """突出 B（最优 coreset）与 Rand1400（同帧数公平对照）。"""
    for bar, name in zip(bars, methods):
        if name == "B":
            bar.set_linewidth(2.4)
            bar.set_edgecolor("#1a1a1a")
        elif name == "Rand1400":
            bar.set_linewidth(1.8)
            bar.set_edgecolor("#5c4033")
            bar.set_hatch("///")


def plot_overall_metrics_panel(df, out_dir):
    """
    图1：MSE/MAE/R2 三联图。含 episode baseline、帧级随机 Rand1400 与 coreset A/B/C。
    """
    metrics = [
        ("test_mse", "Test MSE", "lower is better"),
        ("test_mae", "Test MAE", "lower is better"),
        ("test_r2", "Test R²", "higher is better"),
    ]

    labels = df["method_label"].astype(str).tolist()
    methods = df["method"].astype(str).tolist()
    n_methods = len(df)
    fig_w = max(16, 3.2 * n_methods)

    fig, axes = plt.subplots(1, 3, figsize=(fig_w, 5.0))

    for ax, (col, title, subtitle) in zip(axes, metrics):
        colors = [METHOD_COLORS[m] for m in methods]
        bars = ax.bar(
            labels,
            df[col],
            color=colors,
            edgecolor="black",
            linewidth=0.7,
        )

        ax.set_title(f"{title}\n({subtitle})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Method")
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelsize=9)

        if col in ["test_mse", "test_mae"]:
            add_value_labels(ax, fmt="{:.4f}", y_offset_ratio=0.015)
        else:
            add_value_labels(ax, fmt="{:.3f}", y_offset_ratio=0.015)

        _highlight_bars(bars, methods)

    fig.suptitle(
        "Overall Test Performance (episode-level test, n=3200)\n"
        "Rand1400 = random 1400 frames from train pool (fair frame budget)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig01_overall_metrics_panel.png", bbox_inches="tight")
    plt.close(fig)


def plot_mse_mae_rank(df, out_dir):
    """
    图2：MSE/MAE 排名图，突出 B 最低。
    """
    df_rank = df.copy()
    x = np.arange(len(df_rank))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        df_rank["test_mse"],
        width,
        label="MSE",
        color="#72B7B2",
        edgecolor="black",
        linewidth=0.7,
    )
    ax.bar(
        x + width / 2,
        df_rank["test_mae"],
        width,
        label="MAE",
        color="#F58518",
        edgecolor="black",
        linewidth=0.7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [METHOD_LABELS.get(m, m) for m in df_rank["method"].astype(str)]
    )
    ax.set_ylabel("Error")
    ax.set_xlabel("Method")
    ax.set_title("Test Error Comparison: MSE and MAE", fontsize=14, fontweight="bold")
    ax.legend()

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8, padding=3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig02_mse_mae_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_improvement_vs_baseline(df, out_dir):
    """
    图3：B 相对 Baseline 改进百分比。
    """
    base = df[df["method"].astype(str) == "Baseline"].iloc[0]
    b = df[df["method"].astype(str) == "B"].iloc[0]

    mse_reduction = (base["test_mse"] - b["test_mse"]) / base["test_mse"] * 100
    mae_reduction = (base["test_mae"] - b["test_mae"]) / base["test_mae"] * 100
    r2_gain = (b["test_r2"] - base["test_r2"]) / base["test_r2"] * 100

    labels = ["MSE reduction", "MAE reduction", "R2 relative gain"]
    values = [mse_reduction, mae_reduction, r2_gain]
    colors = ["#54A24B", "#54A24B", "#4C78A8"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.7)

    ax.set_ylabel("Improvement over Baseline (%)")
    ax.set_title("Algorithm B Improvement over Baseline", fontsize=14, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.4,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_dir / "fig03_b_improvement_over_baseline.png", bbox_inches="tight")
    plt.close(fig)


def _dict_to_array(x, n_dim=14):
    if isinstance(x, dict):
        return np.array([x[str(i)] for i in range(n_dim)], dtype=float)
    return np.array(x, dtype=float)


def plot_per_dim_metric(
    methods,
    out_dir,
    metric_name="per_dim_mse",
    ylabel="Per-dimension MSE",
    filename="fig04_per_dim_mse.png",
):
    """
    图4/5：逐维 MSE/MAE。
    """
    n_dim = 14
    x = np.arange(n_dim)
    active = [m for m in METHOD_ORDER if m in methods]
    n_active = len(active)
    width = min(0.16, 0.72 / max(n_active, 1))
    center = (n_active - 1) / 2

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, method in enumerate(active):
        values = _dict_to_array(methods[method][metric_name], n_dim=n_dim)
        offset = (i - center) * width
        ax.bar(
            x + offset,
            values,
            width=width,
            label=method,
            color=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=0.4,
        )

    ax.set_xlabel("Action dimension")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " by Action Dimension", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(n_dim)])
    ax.legend(ncol=4, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / filename, bbox_inches="tight")
    plt.close(fig)


def plot_sample_efficiency(df, out_dir):
    """
    图6：样本效率。横轴训练样本数，纵轴 MSE/MAE。
    """
    fig, ax1 = plt.subplots(figsize=(8, 5))

    colors = [METHOD_COLORS[m] for m in df["method"].astype(str)]

    ax1.scatter(
        df["n_samples"],
        df["test_mse"],
        s=130,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
        label="MSE",
        marker="o",
    )

    for _, row in df.iterrows():
        m = str(row["method"])
        ax1.text(
            row["n_samples"] + 10,
            row["test_mse"],
            METHOD_LABELS.get(m, m).replace("\n", " "),
            fontsize=9,
            va="center",
            fontweight="bold" if m in HIGHLIGHT_METHODS else "normal",
        )

    ax1.set_xlabel("Number of training frames")
    ax1.set_ylabel("Test MSE")
    ax1.set_title("Sample Efficiency: Fewer Frames, Lower Test Error", fontsize=14, fontweight="bold")

    base = df[df["method"].astype(str) == "Baseline"].iloc[0]
    b = df[df["method"].astype(str) == "B"].iloc[0]

    if "Rand1400" in df["method"].astype(str).values:
        r = df[df["method"].astype(str) == "Rand1400"].iloc[0]
        ax1.annotate(
            "Frame-level 1400f:\nRand1400 ≈ B ≪ episode Baseline",
            xy=(r["n_samples"], r["test_mse"]),
            xytext=(r["n_samples"] + 120, r["test_mse"] + 0.012),
            arrowprops=dict(arrowstyle="->", lw=1.2),
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
        )
    else:
        ax1.annotate(
            "B uses fewer frames\nand achieves lower MSE",
            xy=(b["n_samples"], b["test_mse"]),
            xytext=(b["n_samples"] + 80, b["test_mse"] + 0.002),
            arrowprops=dict(arrowstyle="->", lw=1.2),
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
        )

    fig.tight_layout()
    fig.savefig(out_dir / "fig06_sample_efficiency_mse.png", bbox_inches="tight")
    plt.close(fig)


def plot_retention_vs_performance(df, out_dir):
    """
    图7：保留率 vs MSE。注意 CSV 中 retention_ratio 是全数据占比：A/B/C=0.07, Baseline=0.08。
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = [METHOD_COLORS[m] for m in df["method"].astype(str)]

    ax.scatter(
        df["retention_ratio"] * 100,
        df["test_mse"],
        s=140,
        color=colors,
        edgecolor="black",
        linewidth=0.9,
    )

    for _, row in df.iterrows():
        m = str(row["method"])
        ax.text(
            row["retention_ratio"] * 100 + 0.05,
            row["test_mse"],
            METHOD_LABELS.get(m, m).replace("\n", " "),
            fontsize=9,
            va="center",
            fontweight="bold" if m in HIGHLIGHT_METHODS else "normal",
        )

    ax.set_xlabel("Retention ratio over all frames (%)")
    ax.set_ylabel("Test MSE")
    ax.set_title("Retention Ratio vs Test MSE", fontsize=14, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig07_retention_vs_mse.png", bbox_inches="tight")
    plt.close(fig)


def copy_existing_interpretability_figures(out_dir):
    """
    将已有的聚类/PCA图复制到 results_final，并重命名。
    """
    candidates = [
        ("results/cluster_size_distribution_B.png", "fig08_cluster_size_distribution_B.png"),
        ("results/pca_2d_coverage_B.png", "fig09_pca_2d_coverage_B.png"),
    ]

    for src, dst in candidates:
        src_path = Path(src)
        if src_path.exists():
            shutil.copy(src_path, out_dir / dst)
            print(f"[OK] copied {src_path} -> {out_dir / dst}")
        else:
            print(f"[WARN] missing {src_path}, skip.")


def main():
    out_dir = Path("results_final")
    ensure_dir(out_dir)

    df = load_overall_metrics("logs/model_comparison_table_with_mse.csv")
    methods = load_json_metrics("logs/test_metrics_with_mse.json")

    plot_overall_metrics_panel(df, out_dir)
    plot_mse_mae_rank(df, out_dir)
    plot_improvement_vs_baseline(df, out_dir)
    plot_per_dim_metric(
        methods,
        out_dir,
        metric_name="per_dim_mse",
        ylabel="Per-dimension MSE",
        filename="fig04_per_dim_mse.png",
    )
    plot_per_dim_metric(
        methods,
        out_dir,
        metric_name="per_dim_mae",
        ylabel="Per-dimension MAE",
        filename="fig05_per_dim_mae.png",
    )
    plot_sample_efficiency(df, out_dir)
    plot_retention_vs_performance(df, out_dir)
    copy_existing_interpretability_figures(out_dir)

    print("\n[Done] Final report figures generated in results_final/")
    print("Recommended figures:")
    for p in sorted(out_dir.glob("*.png")):
        print(" -", p)


if __name__ == "__main__":
    main()