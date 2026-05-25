"""
附录 B-12：报告用 Markdown 表格导出（勿手改数字）

功能: 从 model_comparison_table_with_mse.csv 生成表1~4 及相对变化摘要 JSON；并调用 07c 生成复盘笔记。
输出: logs/table_*.md, report_metric_summary.json, logs/实验复盘_YYYYMMDD.md
用法: python scripts/07b_export_report_tables.py  （需先运行 07）
"""

import json
from pathlib import Path

import pandas as pd


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def _load_split_meta():
    """Episode / frame retention for report tables."""
    meta = {
        "train_pool_frames": 14000,
        "train_episodes": 35,
        "baseline_episodes": 4,
        "baseline_frames": 1600,
        "coreset_frames": 1400,
    }
    summary = Path("logs/coreset_summary.json")
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        meta["train_pool_frames"] = s.get("train_pool_frames", meta["train_pool_frames"])
        meta["coreset_frames"] = s.get("target_size_10pct", meta["coreset_frames"])
    baseline = Path("logs/baseline_metrics.json")
    if baseline.exists():
        b = json.loads(baseline.read_text(encoding="utf-8"))
        meta["baseline_episodes"] = b.get("n_baseline_episodes", meta["baseline_episodes"])
        meta["baseline_frames"] = b.get("n_train", meta["baseline_frames"])
        meta["train_episodes"] = len(b.get("train_episodes_pool", [])) or meta["train_episodes"]
    pool = meta["train_pool_frames"]
    meta["baseline_frame_retention_pct"] = 100 * meta["baseline_frames"] / pool
    meta["coreset_frame_retention_pct"] = 100 * meta["coreset_frames"] / pool
    meta["baseline_episode_retention_pct"] = 100 * meta["baseline_episodes"] / meta["train_episodes"]
    meta["coreset_episode_retention_pct"] = meta["coreset_frame_retention_pct"]  # 10% of train pool
    return meta


def main():
    csv_path = Path("logs/model_comparison_table_with_mse.csv")
    out_dir = Path("logs")
    out_dir.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(csv_path)
    split_meta = _load_split_meta()
    bl = df[df["method"] == "Baseline"].iloc[0]
    bl_mae = float(bl["test_mae"])
    bl_mse = float(bl["test_mse"])

    order = ["Baseline", "A", "B", "C"]
    df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)
    df = df.sort_values("method")

    # ===== 表 1 baseline only =====
    md1 = (
        "|指标|测试集|\n"
        "|---|--:|\n"
        f"|**MSE**|{fmt(bl['test_mse'], 6)}|\n"
        f"|**MAE**|{fmt(bl['test_mae'], 6)}|\n"
        f"|**R²**|{fmt(bl['test_r2'], 6)}|\n"
    )
    (out_dir / "table_baseline_only.md").write_text(md1, encoding="utf-8")

    # ===== 表 2/3/4/附录A.4 共用（精简版）=====
    df2 = df[["method", "n_samples", "retention_ratio", "test_mse", "test_mae", "test_r2"]].copy()
    df2.rename(
        columns={
            "method": "方法",
            "n_samples": "训练frames数",
            "retention_ratio": "Frame retention",
            "test_mse": "Test MSE",
            "test_mae": "Test MAE",
            "test_r2": "Test R²",
        },
        inplace=True,
    )
    df2["Frame retention"] = df2["Frame retention"].map(lambda x: f"{x * 100:.2f}%")
    df2["Test MSE"] = df2["Test MSE"].map(lambda x: fmt(x, 6))
    df2["Test MAE"] = df2["Test MAE"].map(lambda x: fmt(x, 6))
    df2["Test R²"] = df2["Test R²"].map(lambda x: fmt(x, 6))
    (out_dir / "table_overall_metrics.md").write_text(df2.to_markdown(index=False), encoding="utf-8")

    # ===== 表 2 完整对比（含 episode retention）=====
    rows2 = []
    for _, r in df.iterrows():
        m = r["method"]
        if m == "Baseline":
            ep_n = split_meta["baseline_episodes"]
            ep_ret = split_meta["baseline_episode_retention_pct"]
            fr_ret = split_meta["baseline_frame_retention_pct"]
            conclusion = "随机 episode 子集基线"
        else:
            ep_n = "-"
            ep_ret = "-"
            fr_ret = split_meta["coreset_frame_retention_pct"]
            if m == "B":
                conclusion = "最优（MSE/MAE/R²）"
            elif m == "A":
                conclusion = "时序去冗余"
            else:
                conclusion = "混合策略"
        mae_chg = ""
        if m != "Baseline":
            chg = (r["test_mae"] - bl_mae) / bl_mae
            mae_chg = f"{100 * chg:+.2f}%"
        rows2.append(
            {
                "方案": m,
                "训练episodes数": ep_n,
                "训练frames数": int(r["n_samples"]),
                "Episode retention": f"{ep_ret:.2f}%" if isinstance(ep_ret, float) else ep_ret,
                "Frame retention": f"{fr_ret:.2f}%",
                "Test MSE": fmt(r["test_mse"], 6),
                "Test MAE": fmt(r["test_mae"], 6),
                "Test R²": fmt(r["test_r2"], 6),
                "相对baseline MAE": mae_chg if mae_chg else "-",
                "结论": conclusion,
            }
        )
    (out_dir / "table2_full_comparison.md").write_text(
        pd.DataFrame(rows2).to_markdown(index=False), encoding="utf-8"
    )

    # ===== 表 3 样本效率 =====
    rows3 = []
    for _, r in df.iterrows():
        m = r["method"]
        if m == "Baseline":
            continue
        chg = (r["test_mae"] - bl_mae) / bl_mae
        if chg < -0.1:
            rating = "高效"
        elif chg < 0:
            rating = "中等"
        else:
            rating = "低效"
        rows3.append(
            {
                "算法": m,
                "训练frames数": int(r["n_samples"]),
                "Frame retention": f"{split_meta['coreset_frame_retention_pct']:.2f}%",
                "Test MSE": fmt(r["test_mse"], 6),
                "Test MAE": fmt(r["test_mae"], 6),
                "相对baseline MAE变化": f"{100 * chg:+.2f}%",
                "评价": rating,
            }
        )
    (out_dir / "table3_sample_efficiency.md").write_text(
        pd.DataFrame(rows3).to_markdown(index=False), encoding="utf-8"
    )

    # ===== 表 4 vs baseline =====
    rows4 = []
    for _, r in df.iterrows():
        m = r["method"]
        if m == "Baseline":
            continue
        chg = (r["test_mae"] - bl_mae) / bl_mae
        rows4.append(
            {
                "方法": m,
                "训练数据": f"{int(r['n_samples'])} frames (coreset {m})",
                "Test MSE": fmt(r["test_mse"], 6),
                "Test MAE": fmt(r["test_mae"], 6),
                "相对baseline MAE": f"{100 * chg:+.2f}%",
            }
        )
    (out_dir / "table4_vs_baseline.md").write_text(
        pd.DataFrame(rows4).to_markdown(index=False), encoding="utf-8"
    )

    # ===== 相对变化摘要（报告正文用）=====
    b = df[df["method"] == "B"].iloc[0]
    summary = {
        "B_vs_Baseline_MAE_pct": round(100 * (b["test_mae"] - bl_mae) / bl_mae, 1),
        "B_vs_Baseline_MSE_pct": round(100 * (b["test_mse"] - bl_mse) / bl_mse, 1),
        "baseline_frames": split_meta["baseline_frames"],
        "coreset_frames": split_meta["coreset_frames"],
        "frame_diff": split_meta["baseline_frames"] - split_meta["coreset_frames"],
    }
    (out_dir / "report_metric_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[OK] wrote logs/table_baseline_only.md")
    print("[OK] wrote logs/table_overall_metrics.md")
    print("[OK] wrote logs/table2_full_comparison.md")
    print("[OK] wrote logs/table3_sample_efficiency.md")
    print("[OK] wrote logs/table4_vs_baseline.md")
    print("[OK] wrote logs/report_metric_summary.json")
    print(f"  B vs Baseline MAE: {summary['B_vs_Baseline_MAE_pct']:+.2f}%")
    print(f"  B vs Baseline MSE: {summary['B_vs_Baseline_MSE_pct']:+.2f}%")

    # 自动生成实验复盘笔记（07c）
    import subprocess
    import sys

    script_07c = Path(__file__).resolve().parent / "07c_generate_recap_note.py"
    rc = subprocess.run([sys.executable, str(script_07c)], cwd=Path.cwd(), check=False)
    if rc.returncode != 0:
        print(f"[WARN] 07c recap note failed (exit {rc.returncode})")


if __name__ == "__main__":
    main()
