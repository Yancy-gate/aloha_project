# scripts/01_explore_dataset.py
"""
附录 B-01：数据集探索（可选）

功能: 加载 HuggingFace 数据集，打印字段与动作统计，绘制分布/相关性图。
输入: lerobot/aloha_sim_transfer_cube_human
输出: results/01_dataset_exploration.png
用法: python scripts/01_explore_dataset.py
"""

import json
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_plot_style, save_figure

apply_plot_style()


def explore_aloha_dataset():
    """探索 ALOHA 数据集的结构"""
    
    print("=" * 70)
    print("ALOHA Sim Transfer Cube 数据集探索")
    print("=" * 70)
    
    print("\n[1/5] 正在加载数据集...")
    dataset = load_dataset("lerobot/aloha_sim_transfer_cube_human")
    
    print(f"✓ 数据集加载成功")
    print(f"  - 分割: {list(dataset.keys())}")
    print(f"  - 训练集大小: {len(dataset['train'])} 个样本")
    
    # 探索第一个样本
    print("\n[2/5] 分析数据结构...")
    print("-" * 70)
    
    sample = dataset['train'][0]
    
    print(f"\n样本包含的字段:")
    for key in sample.keys():
        value = sample[key]
        if isinstance(value, (list, np.ndarray)):
            arr = np.array(value)
            print(f"  • {key:20} shape={str(arr.shape):20} dtype={arr.dtype}")
        elif isinstance(value, dict):
            print(f"  • {key:20} dict with keys={list(value.keys())}")
        else:
            print(f"  • {key:20} type={type(value).__name__}")
    
    # 获取关键信息
    print("\n[3/5] 关键信息统计...")
    print("-" * 70)
    
    # 检查动作维度
    if 'action' in sample:
        actions = np.array(sample['action'])
        print(f"\n动作 (Action):")
        print(f"  - 形状: {actions.shape}")
        if actions.ndim == 1:
            print(f"  - 维度: {actions.shape[0]}D (每个样本单步动作)")
            print(f"    * 前7维: 关节角度/位置")
            print(f"    * 后7维: 关节速度/目标")
        else:
            print(f"  - 维度: {actions.shape[1]} DOF")
        print(f"  - 值域: [{actions.min():.3f}, {actions.max():.3f}]")
    
    # 检查观察信息
    if 'observation' in sample:
        obs = sample['observation']
        print(f"\n观察 (Observation):")
        if isinstance(obs, dict):
            for obs_key in obs.keys():
                obs_val = obs[obs_key]
                if isinstance(obs_val, (list, np.ndarray)):
                    arr = np.array(obs_val)
                    print(f"  • {obs_key:20} shape={str(arr.shape)}")
                else:
                    print(f"  • {obs_key:20} type={type(obs_val).__name__}")
    
    # 统计样本和动作统计
    print("\n[4/5] 数据统计...")
    print("-" * 70)
    
    # 收集所有动作
    all_actions = []
    episode_indices = set()
    
    for i, sample in enumerate(dataset['train']):
        if 'action' in sample:
            action = np.array(sample['action'])
            all_actions.append(action)
        if 'episode_index' in sample:
            episode_indices.add(sample['episode_index'])
    
    all_actions = np.array(all_actions)
    
    print(f"\n数据统计:")
    print(f"  - 总样本数: {len(all_actions)}")
    print(f"  - 独立轨迹数: {len(episode_indices)}")
    print(f"  - 动作维度: {all_actions.shape[1]}D")
    print(f"  - 动作值范围: [{all_actions.min():.3f}, {all_actions.max():.3f}]")
    
    print(f"\n动作各维度统计:")
    print(f"  {'维度':5} {'均值':10} {'标准差':10} {'最小值':10} {'最大值':10}")
    print(f"  {'-'*50}")
    for dim in range(all_actions.shape[1]):
        dim_data = all_actions[:, dim]
        print(f"  {dim:5} {dim_data.mean():10.4f} {dim_data.std():10.4f} {dim_data.min():10.4f} {dim_data.max():10.4f}")
    
    # 可视化样本数据
    print("\n[5/5] 可视化样本数据...")
    print("-" * 70)
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 动作值分布（前7维）
        axes[0, 0].hist(all_actions[:, :7].flatten(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('动作值')
        axes[0, 0].set_ylabel('频数')
        axes[0, 0].set_title('动作值分布 (前7维: 关节角度)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 动作值分布（后7维）
        axes[0, 1].hist(all_actions[:, 7:].flatten(), bins=50, color='lightcoral', edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('动作值')
        axes[0, 1].set_ylabel('频数')
        axes[0, 1].set_title('动作值分布 (后7维: 速度/目标)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 各维度的均值和标准差
        dims = np.arange(14)
        means = all_actions.mean(axis=0)
        stds = all_actions.std(axis=0)
        
        axes[1, 0].bar(dims, means, yerr=stds, capsize=5, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('动作维度')
        axes[1, 0].set_ylabel('均值 ± 标准差')
        axes[1, 0].set_title('14D 动作各维度的统计特征')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].set_xticks(range(14))
        
        # 4. 动作维度相关性热力图
        corr_matrix = np.corrcoef(all_actions.T)
        im = axes[1, 1].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 1].set_xlabel('动作维度')
        axes[1, 1].set_ylabel('动作维度')
        axes[1, 1].set_title('动作维度相关性矩阵')
        axes[1, 1].set_xticks(range(14))
        axes[1, 1].set_yticks(range(14))
        plt.colorbar(im, ax=axes[1, 1], label='相关系数')
        
        plt.tight_layout()
        save_figure(plt.gcf(), 'results/01_dataset_exploration.png')
        print("✓ 可视化已保存到: results/01_dataset_exploration.png")
        plt.close()
        
    except Exception as e:
        print(f"⚠ 可视化失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 总结
    print("\n" + "=" * 70)
    print("数据集总结")
    print("=" * 70)
    print(f"""
✓ 数据集加载成功
✓ 样本总数: {len(all_actions)}
✓ 独立轨迹数: {len(episode_indices)}
✓ 动作维度: 14D (7个关节角度 + 7个关节速度/目标)
✓ 输入: 机械臂状态向量 (14D)
✓ 输出: 机械臂目标动作向量 (14D)

数据格式说明:
  • 这是单步动作预测数据集
  • 每个样本独立，但通过 episode_index 可以追溯所属的演示轨迹
  • 用 frame_index 和 episode_index 可以重建完整轨迹序列

后续步骤:
  1. 重新组织数据为轨迹格式 (frames, T, 14)
  2. 用 ResNet-18 提取图像特征 (512维)
  3. 随机采样 10% 数据训练基准模型
  4. 设计脑启发核心集选择算法
  5. 对比实验验证效果提升
    """)
    
    return dataset, all_actions

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    dataset, actions = explore_aloha_dataset()