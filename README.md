# ALOHA 核心集实验

基于 [LeRobot ALOHA Sim Transfer Cube](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) 的离线实验：在 episode 级划分下，用脑启发核心集（A / B / C）从训练帧中选取约 10% 的代表性子集，训练 MLP 预测机械臂动作，并与全量 baseline 比较 MSE / MAE / R²。

## 项目结构

```
aloha_project/
├── act/          # ACT 策略相关代码（上游参考实现）
├── scripts/      # 主实验流水线脚本
├── data/         # 特征、划分、核心集索引（需自行生成，已 gitignore）
├── logs/         # 指标与报告表（已 gitignore）
├── results/      # 图表输出（已 gitignore）
└── docs/         # 实验笔记与附录说明
```

## 环境

建议使用 Python 3.8+ 与虚拟环境：

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install torch torchvision numpy pandas scikit-learn matplotlib datasets huggingface_hub imageio imageio-ffmpeg av Pillow tabulate
```

首次运行需能访问 Hugging Face 以下载数据集。

## 流水线（简要）

按编号顺序执行 `scripts/` 下脚本，典型流程为：

| 步骤 | 脚本 | 说明 |
|------|------|------|
| 可选 | `01_explore_dataset.py` | 数据集结构探索 |
| 1 | `02_extract_features.py` | 提取 540 维特征与 14 维动作 |
| 2 | `02b_make_episode_splits.py` | episode 级 train / val / test 划分 |
| 3 | `04_brain_inspired_selection.py` | 生成核心集 A / B / C |
| 4 | `03_baseline_model.py` | 全量 baseline 训练 |
| 5 | `05_coreset_training.py` | 核心集训练 |
| 6 | `07_compute_metrics_mse.py` | 统一计算测试集指标 |
| 7 | `07b_export_report_tables.py` | 导出 Markdown 对比表 |
| 8 | `08` / `10` / `11` / `12` | 可视化与论文插图 |

更详细的模块说明见 `docs/附录B_源代码条目说明.md`，实验复盘见 `docs/实验复盘笔记_最新.md`。

## 说明

- `data/`、`logs/`、`results/` 等大文件与运行产物默认不纳入版本库。
- `act/` 目录为 ACT 相关参考代码，与本仓库 MLP + 核心集主线相互独立。
