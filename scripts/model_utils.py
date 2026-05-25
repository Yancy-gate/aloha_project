"""
模型与动作切片工具（附录 B-06）

功能:
  - 构建与训练脚本一致的 MLP（默认 540 维输入 → 256 → 128 → output_dim）
  - 支持双臂 14DoF 与单臂 7DoF 对照（left7 / right7）

用法:
  from model_utils import build_mlp, slice_actions, resolve_action_slice
  model = build_mlp(output_dim=7, dropout_rate=0.2)
"""

import os

import torch
import torch.nn as nn


def resolve_device():
    """尊重环境变量 FORCE_CPU=1（避免不兼容 GPU 上跑 cuda）。"""
    if os.environ.get("FORCE_CPU", "").lower() in ("1", "true", "yes"):
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

# action_slice → 输出维度、列切片、文件名后缀
ACTION_SLICES = {
    "full": {"output_dim": 14, "col_slice": slice(0, 14), "suffix": ""},
    "left7": {"output_dim": 7, "col_slice": slice(0, 7), "suffix": "_left7"},
    "right7": {"output_dim": 7, "col_slice": slice(7, 14), "suffix": "_right7"},
}


def resolve_action_slice(action_slice="full"):
    """解析 action_slice 配置；非法取值时抛出 ValueError。"""
    if action_slice not in ACTION_SLICES:
        raise ValueError(f"action_slice must be one of {list(ACTION_SLICES)}")
    return ACTION_SLICES[action_slice]


def slice_actions(actions, action_slice="full"):
    """从 (N,14) 动作矩阵中截取单臂或双臂列。"""
    cfg = resolve_action_slice(action_slice)
    return actions[:, cfg["col_slice"]]


def build_mlp(input_dim=540, output_dim=14, dropout_rate=0.2):
    """工厂函数：返回 MLPModel（含 BatchNorm + Dropout）。"""
    return MLPModel(
        input_dim=input_dim,
        output_dim=output_dim,
        dropout_rate=dropout_rate,
    )


class MLPModel(nn.Module):
    """三层全连接回归网络，用于从多模态特征向量预测动作。"""

    def __init__(
        self,
        input_dim=540,
        hidden_dim1=256,
        hidden_dim2=128,
        output_dim=14,
        dropout_rate=0.2,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout_rate)

        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout_rate)

        self.fc3 = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):
        x = self.drop1(self.relu1(self.bn1(self.fc1(x))))
        x = self.drop2(self.relu2(self.bn2(self.fc2(x))))
        return self.fc3(x)
