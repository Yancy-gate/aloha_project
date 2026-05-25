"""
附录 B-09：核心集 MLP 训练与对比

功能:
  1. 加载 coreset 全局索引 → 取 train 特征/动作子集
  2. 为每个 coreset 训练独立 MLP（默认 1400 frames）
  3. 加载 baseline 权重，在同一 test 集上对比 MSE/MAE/R²
  4. 输出对比曲线与柱状图（Matplotlib）
输入: data/coreset_*.npy, data/features/*.npy, models/baseline*.pth
输出: models/coreset_*_model.pth, data/pred_*_test.npy, logs/coreset_training_results*.json
用法: python scripts/05_coreset_training.py [--action_slice full] [--coresets A B C]
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episode_split_utils import (
    load_episode_split_indices,
    get_episode_level_arrays,
    baseline_train_frame_indices,
    load_episode_ids,
)
from model_utils import build_mlp, resolve_action_slice, resolve_device, slice_actions
from plot_style import apply_plot_style, save_figure, COLORS
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
from datetime import datetime

apply_plot_style()
np.random.seed(42)
torch.manual_seed(42)

# ======================================================================
# 配置与路径
# ======================================================================

CONFIG = {
    'data_dir': 'data',
    'models_dir': 'models',
    'logs_dir': 'logs',
    'results_dir': 'results',
    'batch_size': 64,
    'epochs': 100,
    'lr': 1e-3,
    'patience': 20,
    'device': resolve_device(),
}

# 创建输出目录
for dir_name in ['models_dir', 'logs_dir', 'results_dir']:
    os.makedirs(CONFIG[dir_name], exist_ok=True)

device = CONFIG['device']

# ======================================================================
# 工具函数
# ======================================================================

def load_data(data_dir):
    """加载原始特征和动作数据"""
    features = np.load(os.path.join(data_dir, 'features', 'features.npy'))
    actions = np.load(os.path.join(data_dir, 'features', 'actions.npy'))
    return features, actions

def load_coreset_indices(data_dir, coreset_name):
    """加载核心集索引"""
    path = os.path.join(data_dir, f'coreset_{coreset_name}.npy')
    if not os.path.exists(path):
        raise FileNotFoundError(f"核心集文件不存在: {path}")
    return np.load(path)

def create_data_loaders(X_train, y_train, X_val, y_val, batch_size=64):
    """创建数据加载器"""
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

# ======================================================================
# 模型定义（见 model_utils.build_mlp）
# ======================================================================

# ======================================================================
# 训练函数
# ======================================================================

def train_model(model, train_loader, val_loader, epochs=100, lr=1e-3, patience=20, device='cpu', model_name='模型'):
    """训练模型"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # ReduceLROnPlateau 不支持 verbose 参数
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    model.to(device)
    start_time = time.time()
    
    print(f"\n开始训练 {model_name}...")
    print("=" * 70)
    
    for epoch in range(1, epochs + 1):
        # 训练阶段
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # 学习率调度与早停
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Epoch [{epoch:3d}/{epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {elapsed:.1f}s")
        
        if patience_counter >= patience:
            print(f"[OK] 早停触发 (耐心计数={patience})")
            break
    
    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"[OK] 训练完成 (总耗时: {elapsed:.1f} 秒)")
    
    return model, train_losses, val_losses

# ======================================================================
# 评估函数
# ======================================================================

def evaluate_model(model, X_test, y_test, device='cpu'):
    """评估模型性能"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_test).to(device)
        y_pred = model(X_tensor).cpu().numpy()
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # 各维度的 MAE
    mae_per_dim = np.mean(np.abs(y_test - y_pred), axis=0)
    
    return {
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'mae_per_dim': mae_per_dim,
        'predictions': y_pred
    }

# ======================================================================
# 主流程
# ======================================================================

def main(action_slice="full", coresets=None):
    cfg = resolve_action_slice(action_slice)
    suffix = cfg["suffix"]
    output_dim = cfg["output_dim"]
    if coresets is None:
        coresets = ["A", "B", "C"]

    print("\n" + "=" * 70)
    print(f"ALOHA 核心集训练 (action_slice={action_slice}, dim={output_dim})")
    print("=" * 70)
    print(f"\n使用设备: {device}\n")
    
    # [1] 加载数据
    print("[1/5] 加载数据...")
    features, actions = load_data(CONFIG['data_dir'])
    actions = slice_actions(actions, action_slice)
    print(f"[OK] 数据集加载: {len(features)} 样本")
    print(f"  特征维度: {features.shape[1]}")
    print(f"  动作维度: {actions.shape[1]} (slice={action_slice})")
    
    split_indices = load_episode_split_indices(
        os.path.join(CONFIG['data_dir'], 'split_masks_or_indices.npz')
    )
    X_train_full, y_train_full, X_val_full, y_val_full, X_test, y_test, test_idx = (
        get_episode_level_arrays(features, actions, split_indices)
    )
    n_train_pool = len(X_train_full)
    input_dim = features.shape[1]
    print(f"[OK] Episode-level 划分: 训练 {n_train_pool}, 验证 {len(X_val_full)}, 测试 {len(X_test)}")
    print(f"  (train/val/test episodes: "
          f"{len(split_indices['train'])}/{len(split_indices['val'])}/{len(split_indices['test'])} frames)\n")
    
    # [2] 加载核心集索引
    print("[2/5] 加载核心集索引...")
    try:
        coreset_A_indices = load_coreset_indices(CONFIG['data_dir'], 'A')
        coreset_B_indices = load_coreset_indices(CONFIG['data_dir'], 'B')
        coreset_C_indices = load_coreset_indices(CONFIG['data_dir'], 'C')
        
        print(f"[OK] 算法 A: {len(coreset_A_indices)} 样本 ({100*len(coreset_A_indices)/n_train_pool:.1f}% of train pool)")
        print(f"[OK] 算法 B: {len(coreset_B_indices)} 样本 ({100*len(coreset_B_indices)/n_train_pool:.1f}% of train pool)")
        print(f"[OK] 算法 C: {len(coreset_C_indices)} 样本 ({100*len(coreset_C_indices)/n_train_pool:.1f}% of train pool)\n")
    except FileNotFoundError as e:
        print(f"[ERR] 错误: {e}")
        return
    
    # [3] 训练核心集模型
    print("[3/5] 训练核心集模型...\n")
    
    results = {}
    models = {}
    
    # 训练三个核心集模型
    coreset_map = {"A": coreset_A_indices, "B": coreset_B_indices, "C": coreset_C_indices}
    coreset_map = {k: coreset_map[k] for k in coresets if k in coreset_map}

    for coreset_name, coreset_indices in coreset_map.items():
        print(f"\n{'#' * 70}")
        print(f"核心集 {coreset_name}")
        print(f"{'#' * 70}")
        
        # 核心集帧 = 训练集；val/test 固定为 episode-level 全量
        X_train = features[coreset_indices]
        y_train = actions[coreset_indices]
        X_val = features[split_indices['val']]
        y_val = actions[split_indices['val']]

        print(f"核心集训练: {len(X_train)} frames | val: {len(X_val)} | test: {len(X_test)}")
        
        # 创建数据加载器
        train_loader, val_loader = create_data_loaders(
            X_train, y_train, X_val, y_val, CONFIG['batch_size']
        )
        
        print(f"  模型输入维度: {input_dim}")
        model = build_mlp(input_dim=input_dim, output_dim=output_dim, dropout_rate=0.2).to(device)
        model, train_losses, val_losses = train_model(
            model, train_loader, val_loader,
            epochs=CONFIG['epochs'],
            lr=CONFIG['lr'],
            patience=CONFIG['patience'],
            device=device,
            model_name=f"核心集 {coreset_name}"
        )
        
        # 保存模型
        model_path = os.path.join(CONFIG['models_dir'], f'coreset_{coreset_name}{suffix}_model.pth')
        torch.save(model.state_dict(), model_path)
        print(f"[OK] 模型已保存: {model_path}")

        # 在测试集上评估
        eval_result = evaluate_model(model, X_test, y_test, device)
        np.save(
            os.path.join(CONFIG['data_dir'], f'pred_{coreset_name}{suffix}_test.npy'),
            eval_result['predictions'],
        )

        results[f'coreset_{coreset_name}'] = {
            'mse': float(eval_result['mse']),
            'mae': float(eval_result['mae']),
            'r2': float(eval_result['r2']),
            'coreset_size': len(coreset_indices),
            'coreset_ratio': len(coreset_indices) / n_train_pool,
            'train_losses': [float(x) for x in train_losses],
            'val_losses': [float(x) for x in val_losses],
        }
        
        models[f'coreset_{coreset_name}'] = {
            'model': model,
            'predictions': eval_result['predictions'],
            'mae_per_dim': eval_result['mae_per_dim'],
        }
    
    # [4] 评估基准模型
    print(f"\n{'#' * 70}")
    print("加载基准模型进行对比")
    print(f"{'#' * 70}\n")
    
    baseline_model = build_mlp(
        input_dim=input_dim, output_dim=output_dim, dropout_rate=0.2
    ).to(device)
    baseline_path = os.path.join(CONFIG['models_dir'], f'baseline{suffix}_model.pth')
    if not os.path.exists(baseline_path):
        baseline_path = os.path.join(CONFIG['models_dir'], 'baseline_model.pth')
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    
    eval_result = evaluate_model(baseline_model, X_test, y_test, device)
    try:
        with open('data/baseline_train_episode_ids.json', 'r', encoding='utf-8') as f:
            bl = json.load(f)
        baseline_n = len(baseline_train_frame_indices(
            bl['baseline_episode_ids'], load_episode_ids(), save=False
        ))
    except FileNotFoundError:
        baseline_n = len(split_indices['train'])

    results['baseline'] = {
        'mse': float(eval_result['mse']),
        'mae': float(eval_result['mae']),
        'r2': float(eval_result['r2']),
        'coreset_size': baseline_n,
        'coreset_ratio': baseline_n / n_train_pool,
        'action_slice': action_slice,
        'output_dim': output_dim,
    }
    
    models['baseline'] = {
        'model': baseline_model,
        'predictions': eval_result['predictions'],
        'mae_per_dim': eval_result['mae_per_dim'],
    }
    
    np.save(os.path.join(CONFIG['data_dir'], f'test_actions{suffix}.npy'), y_test)
    np.save(
        os.path.join(CONFIG['data_dir'], f'pred_baseline{suffix}_test.npy'),
        eval_result['predictions'],
    )
    
    print(f"[OK] 基准模型已加载和评估\n")
    
    model_names = ['baseline'] + [f'coreset_{c}' for c in coresets]
    
    # [5] 生成性能对比报告
    print("[4/5] 生成性能对比报告...\n")
    print("=" * 70)
    print("模型性能对比总结")
    print("=" * 70)
    print(f"{'模型':<20} {'样本数':<12} {'保留率':<10} {'MSE':<15} {'MAE':<15} {'R²':<12}")
    print("-" * 70)
    
    for model_name in model_names:
        if model_name not in results:
            continue
        r = results[model_name]
        print(f"{model_name:<20} {r['coreset_size']:<12} {r['coreset_ratio']:<10.1%} "
              f"{r['mse']:<15.6f} {r['mae']:<15.6f} {r['r2']:<12.6f}")
    
    print("=" * 70 + "\n")
    
    # 保存结果为 JSON
    results_json_path = os.path.join(CONFIG['logs_dir'], f'coreset_training_results{suffix}.json')
    with open(results_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[OK] 结果已保存: {results_json_path}\n")
    
    # [6] 生成可视化
    print("[5/5] 生成可视化...\n")
    
    # 可视化 1: 训练曲线对比
    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 2, 1)
    for model_name in model_names:
        if model_name in results and 'train_losses' in results[model_name]:
            plt.plot(results[model_name]['train_losses'], label=model_name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('训练损失 (MSE)', fontsize=12)
    plt.title('训练曲线对比', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for model_name in model_names:
        if model_name in results and 'val_losses' in results[model_name]:
            plt.plot(results[model_name]['val_losses'], label=model_name, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('验证损失 (MSE)', fontsize=12)
    plt.title('验证曲线对比', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(CONFIG['results_dir'], '对比_训练曲线.png')
    save_figure(plt.gcf(), save_path)
    plt.close()
    print(f"[OK] 训练曲线已保存: {save_path}")
    
    # 可视化 2: 性能指标对比（柱状图）
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    mse_values = [results[m]['mse'] for m in model_names]
    mae_values = [results[m]['mae'] for m in model_names]
    r2_values = [results[m]['r2'] for m in model_names]
    
    colors = COLORS[:len(model_names)]
    
    # MSE
    axes[0].bar(model_names, mse_values, color=colors)
    axes[0].set_ylabel('MSE', fontsize=12)
    axes[0].set_title('均方误差对比', fontsize=12, fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(mse_values):
        axes[0].text(i, v + 0.00005, f'{v:.6f}', ha='center', fontsize=9)
    
    # MAE
    axes[1].bar(model_names, mae_values, color=colors)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('平均绝对误差对比', fontsize=12, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(mae_values):
        axes[1].text(i, v + 0.0005, f'{v:.6f}', ha='center', fontsize=9)
    
    # R²
    axes[2].bar(model_names, r2_values, color=colors)
    axes[2].set_ylabel('R² 分数', fontsize=12)
    axes[2].set_title('决定系数对比', fontsize=12, fontweight='bold')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].set_ylim([0.95, 1.0])
    for i, v in enumerate(r2_values):
        axes[2].text(i, v + 0.001, f'{v:.6f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    save_path = os.path.join(CONFIG['results_dir'], '对比_性能指标.png')
    save_figure(fig, save_path)
    plt.close()
    print(f"[OK] 性能指标图已保存: {save_path}")
    
    # 可视化 3: 各维度 MAE 对比
    n_plot = len(model_names)
    n_cols = min(2, n_plot)
    n_rows = int(np.ceil(n_plot / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 5 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    if output_dim == 14:
        dim_labels = [
            '关节1', '关节2', '关节3', '关节4', '关节5', '关节6', '关节7',
            '速度1', '速度2', '速度3', '速度4', '速度5', '速度6', '速度7',
        ]
    else:
        dim_labels = [f'D{i}' for i in range(output_dim)]

    for idx, model_name in enumerate(model_names):
        mae_per_dim = models[model_name]['mae_per_dim']
        ax = axes[idx]
        ax.bar(range(output_dim), mae_per_dim, color=colors[idx % len(colors)], alpha=0.7)
        ax.set_xlabel('动作维度', fontsize=10)
        ax.set_ylabel('MAE', fontsize=10)
        ax.set_title(f'{model_name} - 各维度误差', fontsize=11, fontweight='bold')
        ax.set_xticks(range(output_dim))
        ax.set_xticklabels(dim_labels, rotation=45, ha='right', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    for j in range(n_plot, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(CONFIG['results_dir'], f'对比_各维度误差{suffix}.png')
    save_figure(fig, save_path)
    plt.close()
    print(f"[OK] 各维度误差图已保存: {save_path}")
    
    # 可视化 4: 样本效率分析
    plt.figure(figsize=(10, 6))
    
    sample_sizes = [results[m]['coreset_size'] for m in model_names]
    mae_values = [results[m]['mae'] for m in model_names]
    
    plot_colors = colors[:len(model_names)]
    plt.scatter(sample_sizes, mae_values, s=200, c=plot_colors, alpha=0.7, edgecolors='black', linewidth=2)
    
    for i, model_name in enumerate(model_names):
        plt.annotate(model_name, 
                    (sample_sizes[i], mae_values[i]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))
    
    plt.xlabel('样本数', fontsize=12, fontweight='bold')
    plt.ylabel('平均绝对误差 (MAE)', fontsize=12, fontweight='bold')
    plt.title('样本效率分析: 样本数 vs 预测精度', fontsize=13, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(CONFIG['results_dir'], '对比_样本效率.png')
    save_figure(plt.gcf(), save_path)
    plt.close()
    print(f"[OK] 样本效率图已保存: {save_path}")
    
    # [7] 最终总结
    print("\n" + "=" * 70)
    print("[OK] Week 2 Day 5 完成！核心集模型训练与对比分析完毕")
    print("=" * 70)
    print("\n后续步骤:")
    print("  1. 分析对比结果，撰写核心集方法的有效性评估")
    print("  2. 准备 Week 3 的研究报告与演示")
    print("  3. 重点突出脑启发算法的创新点")
    print()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--action_slice', choices=['full', 'left7', 'right7'], default='full',
    )
    parser.add_argument(
        '--coresets', type=str, default='A,B,C',
        help='Comma-separated coresets to train, e.g. B or A,B,C',
    )
    args = parser.parse_args()
    coresets = [c.strip().upper() for c in args.coresets.split(',') if c.strip()]
    main(action_slice=args.action_slice, coresets=coresets)