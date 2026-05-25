"""
附录 B-08：Baseline MLP 训练（episode-level split）

功能:
  - 从 train episode 池随机抽 10% episodes（约 4 ep / 1600 frames）训练 MLP
  - 在统一 test 集（3200 frames）上评估并保存预测
输入: data/features/*.npy, data/split_masks_or_indices.npz
输出: models/baseline_model.pth, data/pred_baseline_test.npy, logs/baseline_metrics.json
用法: python scripts/03_baseline_model.py [--action_slice full|left7|right7]
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path
import time
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episode_split_utils import (
    load_episode_split_indices,
    load_episode_splits,
    load_episode_ids,
    sample_baseline_train_episodes,
    baseline_train_frame_indices,
)
from model_utils import build_mlp, resolve_action_slice, resolve_device, slice_actions
from plot_style import apply_plot_style, save_figure

apply_plot_style()

# ==================== 数据集定义 ====================
class ALOHADataset(Dataset):
    """ALOHA 特征-动作对数据集"""

    def __init__(self, features_path, actions_path, action_slice="full"):
        self.features = np.load(features_path).astype(np.float32)
        actions = np.load(actions_path).astype(np.float32)
        self.actions = slice_actions(actions, action_slice)

        assert len(self.features) == len(self.actions), "特征和动作数量不匹配"
        print(f"[OK] 数据集加载: {len(self.features)} 样本")
        print(f"  特征维度: {self.features.shape[1]}")
        print(f"  动作维度: {self.actions.shape[1]} (slice={action_slice})")
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.features[idx]), torch.from_numpy(self.actions[idx])


# ==================== 模型定义 ====================
# 使用 model_utils.build_mlp（Baseline dropout=0.2）

# ==================== 训练函数 ====================
def train_baseline_model(train_loader, val_loader, epochs=100, lr=1e-3, device='cpu', output_dim=14):
    """
    训练基准模型
    """
    sample_features, _ = next(iter(train_loader))
    input_dim = sample_features.shape[1]
    print(f"  模型输入维度: {input_dim}")
    model = build_mlp(input_dim=input_dim, output_dim=output_dim, dropout_rate=0.2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("\n开始训练...")
    print("=" * 70)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0
        
        for features, actions in train_loader:
            features, actions = features.to(device), actions.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, actions)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * features.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # ===== 验证阶段 =====
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for features, actions in val_loader:
                features, actions = features.to(device), actions.to(device)
                outputs = model(features)
                loss = criterion(outputs, actions)
                val_loss += loss.item() * features.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # ===== 学习率调整和早停 =====
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 每 10 个 epoch 打印一次
        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch+1:3d}/{epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {elapsed:.1f}s")
        
        # 早停条件
        if patience_counter >= 20:
            print(f"[OK] 早停触发 (耐心计数: {patience_counter})")
            break
    
    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"[OK] 训练完成 (总耗时: {elapsed:.1f} 秒)")
    
    return model, train_losses, val_losses


# ==================== 评估函数 ====================
def evaluate_model(model, test_loader, device='cpu'):
    """
    评估模型性能
    """
    model.eval()
    criterion = nn.MSELoss()
    
    all_predictions = []
    all_targets = []
    test_loss = 0.0
    
    with torch.no_grad():
        for features, actions in test_loader:
            features, actions = features.to(device), actions.to(device)
            outputs = model(features)
            loss = criterion(outputs, actions)
            
            test_loss += loss.item() * features.size(0)
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(actions.cpu().numpy())
    
    test_loss /= len(test_loader.dataset)
    
    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # 计算指标
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(mse)
    
    # 按维度计算 MAE
    mae_per_dim = np.mean(np.abs(predictions - targets), axis=0)
    
    # 计算 R² 分数
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets, axis=0)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return {
        'test_loss': test_loss,
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mae_per_dim': mae_per_dim,
        'predictions': predictions,
        'targets': targets
    }


# ==================== 可视化函数 ====================
def plot_training_curves(train_losses, val_losses, save_path='results/baseline_training_curve.png'):
    """
    绘制训练曲线
    """
    Path('results').mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 线性尺度
    axes[0].plot(train_losses, label='训练损失', linewidth=2, alpha=0.8)
    axes[0].plot(val_losses, label='验证损失', linewidth=2, alpha=0.8)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('训练曲线 (线性尺度)', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # 对数尺度
    axes[1].semilogy(train_losses, label='训练损失', linewidth=2, alpha=0.8)
    axes[1].semilogy(val_losses, label='验证损失', linewidth=2, alpha=0.8)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MSE Loss (log scale)', fontsize=12)
    axes[1].set_title('训练曲线 (对数尺度)', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    save_figure(fig, save_path)
    print(f"[OK] 训练曲线已保存: {save_path}")
    plt.close()


def plot_error_distribution(eval_results, save_path='results/baseline_error_distribution.png'):
    """
    绘制误差分析图
    """
    Path('results').mkdir(exist_ok=True)
    
    predictions = eval_results['predictions']
    targets = eval_results['targets']
    errors = predictions - targets
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 子图 1: 预测 vs 真实值散点图
    axes[0, 0].scatter(targets.flatten(), predictions.flatten(), alpha=0.5, s=10)
    axes[0, 0].plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', linewidth=2)
    axes[0, 0].set_xlabel('真实值', fontsize=11)
    axes[0, 0].set_ylabel('预测值', fontsize=11)
    axes[0, 0].set_title('预测 vs 真实值', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 子图 2: 误差分布直方图
    axes[0, 1].hist(errors.flatten(), bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('预测误差', fontsize=11)
    axes[0, 1].set_ylabel('频数', fontsize=11)
    axes[0, 1].set_title('误差分布', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 子图 3: 各维度 MAE
    mae_per_dim = eval_results['mae_per_dim']
    n_dims = len(mae_per_dim)
    dims = np.arange(n_dims)
    if n_dims == 14:
        colors = ['#1f77b4'] * 7 + ['#ff7f0e'] * 7
        xlabel = '维度 (0-6: 关节角度, 7-13: 关节速度)'
    else:
        colors = ['#1f77b4'] * n_dims
        xlabel = f'维度 (0-{n_dims - 1}: 单臂 7DoF)'
    axes[1, 0].bar(dims, mae_per_dim, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel(xlabel, fontsize=11)
    axes[1, 0].set_ylabel('平均绝对误差 (MAE)', fontsize=11)
    axes[1, 0].set_title('各维度 MAE 对比', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 子图 4: 文本统计信息
    axes[1, 1].axis('off')
    if n_dims == 14:
        stats_text = f"""
基准模型性能指标

测试集MSE:     {eval_results['mse']:.6f}
测试集RMSE:    {eval_results['rmse']:.6f}
测试集MAE:     {eval_results['mae']:.6f}
R² 分数:       {eval_results['r2']:.6f}

关节角度 MAE (0-6 维):
  平均值: {np.mean(mae_per_dim[:7]):.6f}
  最大值: {np.max(mae_per_dim[:7]):.6f}
  最小值: {np.min(mae_per_dim[:7]):.6f}

关节速度 MAE (7-13 维):
  平均值: {np.mean(mae_per_dim[7:]):.6f}
  最大值: {np.max(mae_per_dim[7:]):.6f}
  最小值: {np.min(mae_per_dim[7:]):.6f}
    """
    else:
        stats_text = f"""
基准模型性能指标

测试集MSE:     {eval_results['mse']:.6f}
测试集RMSE:    {eval_results['rmse']:.6f}
测试集MAE:     {eval_results['mae']:.6f}
R² 分数:       {eval_results['r2']:.6f}

单臂 MAE (0-{n_dims - 1} 维):
  平均值: {np.mean(mae_per_dim):.6f}
  最大值: {np.max(mae_per_dim):.6f}
  最小值: {np.min(mae_per_dim):.6f}
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                    verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    save_figure(fig, save_path)
    print(f"[OK] 误差分析图已保存: {save_path}")
    plt.close()


# ==================== 主函数 ====================
def main(action_slice="full"):
    cfg = resolve_action_slice(action_slice)
    suffix = cfg["suffix"]
    output_dim = cfg["output_dim"]

    print("=" * 70)
    print(f"ALOHA 基准模型训练 (action_slice={action_slice}, dim={output_dim})")
    print("=" * 70)
    
    # 设置设备
    device = resolve_device()
    print(f"\n使用设备: {device}")
    
    # 创建目录
    Path('models').mkdir(exist_ok=True)
    Path('results').mkdir(exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    
    # episode-level: baseline 从 train episodes 中随机抽 10% episodes
    print("\n[1/5] 加载数据...")
    dataset = ALOHADataset(
        'data/features/features.npy', 'data/features/actions.npy', action_slice=action_slice
    )
    split_indices = load_episode_split_indices()
    splits = load_episode_splits()
    episode_ids = load_episode_ids()

    baseline_info = sample_baseline_train_episodes(
        splits['train_episodes'], ratio=0.1, seed=splits.get('seed', 42)
    )
    baseline_episodes = baseline_info['baseline_episode_ids']
    baseline_frame_idx = baseline_train_frame_indices(baseline_episodes, episode_ids)

    train_dataset = Subset(dataset, baseline_frame_idx.tolist())
    val_dataset = Subset(dataset, split_indices['val'].tolist())
    test_dataset = Subset(dataset, split_indices['test'].tolist())

    train_size = len(train_dataset)
    val_size = len(val_dataset)
    test_size = len(test_dataset)
    print(f"[OK] Baseline 训练: {len(baseline_episodes)} episodes -> {train_size} frames (10% of train eps)")
    print(f"[OK] Val/Test: {val_size} / {test_size} frames "
          f"({len(splits['val_episodes'])} / {len(splits['test_episodes'])} episodes)")
    
    # 创建数据加载器
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"[OK] 数据加载器创建完成 (batch_size={batch_size})")
    
    # 训练模型
    print("\n[2/5] 训练基准模型...")
    model, train_losses, val_losses = train_baseline_model(
        train_loader, val_loader, epochs=100, lr=1e-3, device=device, output_dim=output_dim
    )
    
    # 评估模型
    print("\n[3/5] 评估模型...")
    eval_results = evaluate_model(model, test_loader, device=device)
    print(f"[OK] 测试集 MSE: {eval_results['mse']:.6f}")
    print(f"[OK] 测试集 MAE: {eval_results['mae']:.6f}")
    print(f"[OK] R² 分数: {eval_results['r2']:.6f}")

    np.save(f"data/pred_baseline{suffix}_test.npy", eval_results["predictions"])
    print(f"[OK] 测试集预测已保存: data/pred_baseline{suffix}_test.npy")

    torch.save(model.state_dict(), f'models/baseline{suffix}_model.pth')
    print(f"[OK] 模型已保存: models/baseline{suffix}_model.pth")
    
    print("\n[4/5] 保存模型和结果...")

    metrics = {
        'action_slice': action_slice,
        'output_dim': output_dim,
        'split_type': 'episode_level',
        'baseline_sampling': '10% train episodes',
        'n_baseline_episodes': len(baseline_episodes),
        'baseline_episode_ids': baseline_episodes,
        'n_train': train_size,
        'n_val': val_size,
        'n_test': test_size,
        'train_episodes_pool': splits['train_episodes'],
        'val_episodes': splits['val_episodes'],
        'test_episodes': splits['test_episodes'],
        'train_loss': train_losses[-1],
        'val_loss': val_losses[-1],
        'test_mse': float(eval_results['mse']),
        'test_mae': float(eval_results['mae']),
        'test_rmse': float(eval_results['rmse']),
        'r2_score': float(eval_results['r2']),
        'mae_per_dimension': eval_results['mae_per_dim'].tolist()
    }
    
    metrics_path = f'logs/baseline{suffix}_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] 指标已保存: {metrics_path}")
    
    # 绘制图表
    print("\n[5/5] 生成可视化...")
    plot_training_curves(train_losses, val_losses, save_path=f'results/baseline{suffix}_training_curve.png')
    plot_error_distribution(eval_results, save_path=f'results/baseline{suffix}_error_distribution.png')
    
    print("\n" + "=" * 70)
    print("[OK] Week 2 Day 3 完成！基准模型训练完毕")
    print("=" * 70)
    print("\n后续步骤:")
    print("  1. Day 4: 生成核心集选择算法")
    print("  2. Day 5: 用三个核心集训练模型")
    print("  3. Day 6: 完成对比分析和报告")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--action_slice', choices=['full', 'left7', 'right7'], default='full',
        help='full=14DoF dual arm; left7/right7=single arm 7DoF',
    )
    args = parser.parse_args()
    main(action_slice=args.action_slice)