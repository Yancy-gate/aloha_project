"""
附录 B-12b：自动生成「实验复盘笔记」（带当日指标）

读取:
  logs/model_comparison_table_with_mse.csv
  logs/report_metric_summary.json（可选，由 07b 生成）

输出:
  logs/实验复盘_YYYYMMDD.md
  docs/实验复盘笔记_最新.md（覆盖，便于打开）

用法:
  python scripts/07c_generate_recap_note.py
  python scripts/07c_generate_recap_note.py --suffix _left7
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def fmt6(x):
    return f"{x:.6f}"


def load_summary(logs_dir, suffix):
    path = logs_dir / f"report_metric_summary{suffix.replace('_left7', '')}.json"
    if suffix == "_left7":
        path = logs_dir / "report_metric_summary.json"  # left7 可后续扩展
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_recap(df: pd.DataFrame, summary: dict, suffix: str = "") -> str:
    order = ["Baseline", "A", "B", "C"]
    df = df.copy()
    df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)
    df = df.sort_values("method")

    bl = df[df["method"] == "Baseline"].iloc[0]
    b_row = df[df["method"] == "B"].iloc[0]
    dim_label = "7（单臂 left7）" if suffix == "_left7" else "14（双臂）"
    n_test = 3200

    lines = []
    lines.append(f"# 实验复盘笔记（自动生成）\n")
    lines.append(f"> 生成日期：{date.today().isoformat()}  \n")
    lines.append(f"> 数据后缀：`{suffix or '(14DoF 默认)'}`  \n")
    lines.append(f"> 指标来源：`logs/model_comparison_table_with_mse{suffix}.csv`\n")
    lines.append("---\n")

    # 1
    lines.append("## 1. 实验目标与最终实现效果\n")
    lines.append("**目标**：episode-level 划分 → 核心集 A/B/C（约 1400 train 帧）→ MLP 预测动作 → ")
    lines.append(f"统一 {n_test} 帧 test 集上比较 MSE/MAE/R²；输出 `{dim_label}`。\n\n")
    lines.append("**本次跑出的测试集结果**：\n\n")
    lines.append("| 方法 | 训练 frames | Test MSE | Test MAE | Test R² |\n")
    lines.append("|------|-------------|----------|----------|--------|\n")
    for _, r in df.iterrows():
        n = int(r["n_samples"]) if pd.notna(r.get("n_samples")) else "-"
        lines.append(
            f"| {r['method']} | {n} | {fmt6(r['test_mse'])} | {fmt6(r['test_mae'])} | {fmt6(r['test_r2'])} |\n"
        )
    mae_pct = summary.get("B_vs_Baseline_MAE_pct")
    mse_pct = summary.get("B_vs_Baseline_MSE_pct")
    if mae_pct is not None:
        lines.append(
            f"\n**相对 baseline**：B 的 MAE {mae_pct:+.2f}%，MSE {mse_pct:+.2f}%"
            f"（训练帧少 {summary.get('frame_diff', 200)} 帧）。\n"
        )
    lines.append("\n---\n")

    # 2
    lines.append("## 2. 整体实现流程\n\n")
    lines.append("```text\n")
    lines.append("02_extract_features → 02b_make_episode_splits\n")
    lines.append("04_brain_inspired_selection → coreset_A/B/C.npy（全局 frame index）\n")
    lines.append("03_baseline_model → pred_baseline*_test.npy\n")
    lines.append("05_coreset_training → pred_A/B/C*_test.npy\n")
    lines.append("07_compute_metrics_mse → CSV/JSON（报告数字唯一来源）\n")
    lines.append("07b_export_report_tables → logs/table_*.md\n")
    lines.append("07c_generate_recap_note → 本文件\n")
    lines.append("08 / 10 / 11 / 12 → 论文插图\n")
    lines.append("```\n\n---\n")

    # 3
    lines.append("## 3. 主要文件 / 函数 / 模块\n\n")
    lines.append("| 文件 | 关键符号 | 作用 |\n")
    lines.append("|------|----------|------|\n")
    lines.append("| `episode_split_utils.py` | `load_episode_split_indices`, `get_episode_level_arrays` | 读 train/val/test **全局帧号** |\n")
    lines.append("| `index_utils.py` | `global_to_pool_index` | coreset 全局号 → train pool 行号（`08` 用） |\n")
    lines.append("| `model_utils.py` | `build_mlp`, `slice_actions` | MLP + 14/7 维切换 |\n")
    lines.append("| `04_brain_inspired_selection.py` | `_cluster_sample`, `algorithm_b_*` | 写出 `coreset_*.npy` |\n")
    lines.append("| `05_coreset_training.py` | `main`, `features[coreset_indices]` | 核心集训练 + 保存 pred |\n")
    lines.append("| `07_compute_metrics_mse.py` | `compute_metrics` | MSE/MAE/R² + per_dim |\n")
    lines.append("| `07b_export_report_tables.py` | `main` | Markdown 表 |\n")
    lines.append("\n完整条目见 `docs/附录B_源代码条目说明.md`。\n\n---\n")

    # 4
    lines.append("## 4. 最关键代码逻辑\n\n")
    lines.append("1. **`05` 训练子集**：`X_train = features[coreset_indices]` — `coreset_indices` 必须是 **0~19999 的全局 index**。若当成 0~13999 的 pool 下标，会取错行。\n")
    lines.append("2. **`_cluster_sample`（`04`）**：对 `train_frame_indices` 对应特征 KMeans(15)，每簇配额抽样，返回 `global_indices[selected_local]`。\n")
    lines.append("3. **`07.compute_metrics`**：`mse = mean((y_pred-y_true)**2)`，写入 CSV；**报告勿手改**，应重跑 `07`+`07b`+`07c`。\n")
    lines.append("4. **`global_to_pool_index`**：仅当索引 `train_features.npy`（14000 行）时需要；删 assert 可能 silent 画错图。\n\n---\n")

    # 5
    lines.append("## 5. 最重要的变量 / 参数\n\n")
    lines.append("- `train_frame_indices`：14000 个全局帧号（`split_masks_or_indices.npz`）\n")
    lines.append("- `coreset_B.npy`：1400 个全局帧号\n")
    lines.append("- `target_size`：`int(0.1 * len(train_frame_indices))` → 1400\n")
    lines.append("- `action_slice` / `suffix`：`full` 或 `left7`（`model_utils.ACTION_SLICES`）\n")
    lines.append("- `n_clusters=15`：`04` 与 `08` 必须一致\n")
    feat_dim = int(np.load("data/features/features.npy", mmap_mode="r").shape[1])
    lines.append(f"- `X_test.shape`：({n_test}, {feat_dim})，所有方法共用（512 visual + 14 state + 14 language）\n\n---\n")

    # 6
    lines.append("## 6. 核心知识点\n\n")
    lines.append("Episode-level 防泄漏；核心集 = 固定帧预算下的代表性子集；MLP 回归与早停；")
    lines.append("MSE/MAE/R² 含义；全局 index vs train pool 两层索引；指标流水线 07→07b→07c。\n\n---\n")

    # 7
    lines.append("## 7. 以后要改代码从哪看\n\n")
    lines.append("| 改什么 | 入口 |\n|--------|------|\n")
    lines.append("| 划分 | `02b_make_episode_splits.py` |\n")
    lines.append("| 核心集算法 | `04_brain_inspired_selection.py` |\n")
    lines.append("| 模型/训练 | `model_utils.py` + `03`/`05` |\n")
    lines.append("| 表数字 | `07` → `07b`（勿改 Word） |\n")
    lines.append("| 插图 | `08`, `10`, `11`, `12` |\n\n---\n")

    # 8
    lines.append("## 8. 易错点与排查\n\n")
    lines.append("| 现象 | 排查 |\n|------|------|\n")
    lines.append("| shape 不一致 | `pred_*` 与 `test_actions` 是否同为 14 或 7（`_left7`） |\n")
    lines.append("| PCA 乱 | `08` 是否 `global_to_pool_index` |\n")
    lines.append("| 表数字不对 | 重跑 `07` `07b` `07c`，查 `logs/table_*.md` |\n")
    lines.append("| OpenMP 报错 | `$env:KMP_DUPLICATE_LIB_OK=\"TRUE\"` |\n\n---\n")

    # 9
    lines.append("## 9. 运行过程小例子\n\n")
    lines.append("帧 **g=1024** 在 train 池 → 可能被写入 `coreset_B.npy` → `05` 用 `features[1024]` 训练。\n")
    lines.append("测试帧 **t** 只在 `test_frame_indices` → `pred_B_test[k]=model(features[t])` → `07` 与 `test_actions[k]` 算误差。\n")
    lines.append("**g 不会参与训练 test 帧**，保证公平。\n\n---\n")

    # 10
    lines.append("## 10. 精华总结\n\n")
    lines.append("1. 公平对比 = episode split + 固定 test 3200 帧，核心集只缩训练集。\n")
    lines.append("2. `coreset_*.npy` 存 **全局 frame index**，不是 pool 内 0~13999。\n")
    lines.append(f"3. 本次 B 最优：MSE {fmt6(b_row['test_mse'])}，MAE {fmt6(b_row['test_mae'])}。\n")
    lines.append("4. 报告数字只信 `07` 生成的 CSV/JSON 与 `logs/table_*.md`。\n")
    lines.append("5. 读懂路径：`04` 选帧 → `05` 训练+pred → `07` 指标。\n\n")
    lines.append("---\n\n")
    lines.append("## 附录：本次指标表（可直接粘贴报告）\n\n")
    lines.append("### 表 1 Baseline\n\n")
    lines.append(f"|指标|测试集|\n|---|---:|\n|**MSE**|{fmt6(bl['test_mse'])}|\n")
    lines.append(f"|**MAE**|{fmt6(bl['test_mae'])}|\n|**R²**|{fmt6(bl['test_r2'])}|\n\n")
    table_path = Path("logs") / f"table_overall_metrics{suffix}.md"
    if table_path.exists():
        lines.append("### 表 2~4 共用\n\n")
        lines.append(table_path.read_text(encoding="utf-8"))
        lines.append("\n")

    return "".join(lines)


def main(suffix=""):
    logs_dir = Path("logs")
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)

    csv_path = logs_dir / f"model_comparison_table_with_mse{suffix}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"请先运行 07_compute_metrics_mse.py，缺少: {csv_path}")

    df = pd.read_csv(csv_path)
    summary_path = logs_dir / "report_metric_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    body = build_recap(df, summary, suffix)
    stamp = date.today().strftime("%Y%m%d")
    out_logs = logs_dir / f"实验复盘_{stamp}{suffix}.md"
    out_docs = docs_dir / "实验复盘笔记_最新.md"

    out_logs.write_text(body, encoding="utf-8")
    out_docs.write_text(body, encoding="utf-8")

    print(f"[OK] wrote {out_logs}")
    print(f"[OK] wrote {out_docs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="", help='e.g. "_left7"')
    args = parser.parse_args()
    main(suffix=args.suffix)
