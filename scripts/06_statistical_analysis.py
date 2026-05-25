"""
附录 B-10：统计显著性检验与预测导出

功能:
  - 在 episode-level test 集上加载 baseline / coreset A/B/C 模型并生成预测
  - 配对 t 检验（逐样本 MAE）：baseline vs 各 coreset，以及 A/B/C 两两比较
  - 样本效率评分（R² 保留比 / 样本减少比）
输出: logs/statistical_analysis_results.json, data/pred_*_test.npy
用法: python scripts/06_statistical_analysis.py
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episode_split_utils import load_episode_split_indices, get_episode_level_arrays, load_episode_splits
from model_utils import build_mlp

# ======================================================================
# JSON 编码器（处理 numpy 类型）
# ======================================================================

class NumpyEncoder(json.JSONEncoder):
    """处理 numpy 数据类型的 JSON 编码器"""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# ======================================================================
# 加载函数
# ======================================================================

def load_coreset_results():
    """加载核心集训练结果"""
    with open('logs/coreset_training_results.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def load_test_data():
    """加载 episode-level 测试集（3200 frames）。"""
    features = np.load('data/features/features.npy')
    actions = np.load('data/features/actions.npy')
    split_indices = load_episode_split_indices()
    _, _, _, _, X_test, y_test, test_idx = get_episode_level_arrays(
        features, actions, split_indices
    )
    return X_test, y_test, test_idx

# ======================================================================
# 统计分析函数
# ======================================================================

def format_p_value(p_value):
    if p_value == 0.0 or p_value < 1e-300:
        return "<1e-300"
    return f"{p_value:.2e}"


def run_pairwise_analysis_from_predictions(y_test, y_pred_A, y_pred_B, y_pred_C, seed=42):
    """从测试集预测计算逐样本 MAE 与两两 t 检验。"""
    mae_A = np.mean(np.abs(y_test - y_pred_A), axis=1)
    mae_B = np.mean(np.abs(y_test - y_pred_B), axis=1)
    mae_C = np.mean(np.abs(y_test - y_pred_C), axis=1)

    pairwise_raw = {
        "B_vs_A": pairwise_t_test(mae_B, mae_A, "B", "A"),
        "B_vs_C": pairwise_t_test(mae_B, mae_C, "B", "C"),
        "A_vs_C": pairwise_t_test(mae_A, mae_C, "A", "C"),
    }

    standardized = {
        "seed": seed,
        "n_test_frames": len(y_test),
        "metric": "per-sample MAE over 14 dims",
        "means": {
            "A": float(mae_A.mean()),
            "B": float(mae_B.mean()),
            "C": float(mae_C.mean()),
        },
        "pairwise": {
            key: {
                "t": round(v["t_statistic"], 1),
                "p": format_p_value(v["p_value"]),
                "mean_diff": round(v["mean_difference"], 4),
            }
            for key, v in pairwise_raw.items()
        },
    }
    return mae_A, mae_B, mae_C, pairwise_raw, standardized


def load_predictions_from_disk():
    """若存在 pred_*_test.npy，可直接加载用于统计。"""
    pred_A = np.load("data/pred_A_test.npy")
    pred_B = np.load("data/pred_B_test.npy")
    pred_C = np.load("data/pred_C_test.npy")
    y_test = np.load("data/test_actions.npy")
    return pred_A, pred_B, pred_C, y_test


def pairwise_t_test(mae_a, mae_b, name_a, name_b):
    """两模型逐样本 MAE 的配对 t 检验。"""
    t_stat, p_value = stats.ttest_rel(mae_a, mae_b)
    return {
        'comparison': f'{name_a} vs {name_b}',
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'mean_mae_a': float(np.mean(mae_a)),
        'mean_mae_b': float(np.mean(mae_b)),
        'mean_difference': float(np.mean(mae_a) - np.mean(mae_b)),
        'significant_at_0.05': bool(p_value < 0.05),
    }


def paired_t_test(baseline_errors, coreset_errors):
    """配对 t 检验"""
    t_stat, p_value = stats.ttest_rel(baseline_errors, coreset_errors)
    
    mean_diff = np.mean(coreset_errors - baseline_errors)
    std_diff = np.std(coreset_errors - baseline_errors)
    
    return {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'mean_error_difference': float(mean_diff),
        'std_error_difference': float(std_diff),
        'significant_at_0.05': bool(p_value < 0.05),
        'mean_coreset_error': float(np.mean(coreset_errors)),
        'mean_baseline_error': float(np.mean(baseline_errors)),
    }

def sample_efficiency_score(coreset_ratio, baseline_r2, coreset_r2):
    """
    改进的样本效率评分
    
    公式: R²保留比 / 样本减少比
    含义: 每减少 1% 样本，R² 保留多少比例
    
    Score = 1.0: 等比例损失
    Score > 1.0: 高效（性能下降慢于样本减少）✅
    Score < 1.0: 低效（性能下降快于样本减少）
    """
    sample_reduction = 1 - coreset_ratio
    r2_retention = coreset_r2 / baseline_r2
    
    if sample_reduction == 0:
        return 1.0
    
    score = r2_retention / sample_reduction
    return float(score)

def calculate_dimension_stats(y_test, y_pred_baseline, y_pred_coreset):
    """计算各维度误差统计"""
    baseline_errors = np.abs(y_test - y_pred_baseline)
    coreset_errors = np.abs(y_test - y_pred_coreset)
    
    action_dims = [f'关节{i+1}' for i in range(7)] + [f'速度{i+1}' for i in range(7)]
    
    stats_data = []
    for dim in range(14):
        baseline_mae = np.mean(baseline_errors[:, dim])
        coreset_mae = np.mean(coreset_errors[:, dim])
        rel_error = (coreset_mae - baseline_mae) / baseline_mae if baseline_mae > 0 else 0
        
        stats_data.append({
            'dimension': action_dims[dim],
            'baseline_mae': float(baseline_mae),
            'coreset_mae': float(coreset_mae),
            'relative_error_increase': float(rel_error),
        })
    
    return pd.DataFrame(stats_data)

# ======================================================================
# 主程序
# ======================================================================

def main():
    print("\n" + "=" * 80)
    print("ALOHA 核心集方法 - 统计分析与验证 [v2]")
    print("=" * 80 + "\n")
    
    device = 'cpu'
    
    # [1] 加载数据
    print("[1/4] 加载数据...")
    results = load_coreset_results()
    splits = load_episode_splits()
    X_test, y_test, test_idx = load_test_data()
    print(f"[OK] Episode-level 测试集: {len(X_test)} 样本 (test episodes)\n")
    
    # [2] 加载模型并预测
    print("[2/4] 加载模型并预测...")
    
    input_dim = X_test.shape[1]
    output_dim = y_test.shape[1]
    print(f"  特征维度: {input_dim}, 动作维度: {output_dim}")

    def load_and_predict(model_path):
        model = build_mlp(input_dim=input_dim, output_dim=output_dim, dropout_rate=0.2).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(device)
            y_pred = model(X_tensor).cpu().numpy()
        return y_pred
    
    y_pred_baseline = load_and_predict('models/baseline_model.pth')
    y_pred_A = load_and_predict('models/coreset_A_model.pth')
    y_pred_B = load_and_predict('models/coreset_B_model.pth')
    y_pred_C = load_and_predict('models/coreset_C_model.pth')
    print("[OK] 所有模型已加载\n")

    np.save('data/pred_A_test.npy', y_pred_A)
    np.save('data/pred_B_test.npy', y_pred_B)
    np.save('data/pred_C_test.npy', y_pred_C)
    np.save('data/pred_baseline_test.npy', y_pred_baseline)
    np.save('data/test_actions.npy', y_test)
    print("[OK] 测试集预测已保存: data/pred_*_test.npy, pred_baseline_test.npy\n")
    
    # [3] 统计检验
    print("[3/4] 执行统计显著性检验...\n")
    
    mae_baseline = np.mean(np.abs(y_test - y_pred_baseline), axis=1)
    mae_A, mae_B, mae_C, coreset_pairwise_tests, pairwise_report = run_pairwise_analysis_from_predictions(
        y_test, y_pred_A, y_pred_B, y_pred_C, seed=splits.get("seed", 42)
    )
    
    baseline_errors = np.abs(y_test - y_pred_baseline).flatten()
    
    statistical_results = {
        'coreset_A': paired_t_test(baseline_errors, np.abs(y_test - y_pred_A).flatten()),
        'coreset_B': paired_t_test(baseline_errors, np.abs(y_test - y_pred_B).flatten()),
        'coreset_C': paired_t_test(baseline_errors, np.abs(y_test - y_pred_C).flatten()),
    }
    
    print("=" * 80)
    print("配对 t 检验结果 (基准 vs 核心集)")
    print("=" * 80)
    for coreset_name, stats_data in statistical_results.items():
        print(f"\n{coreset_name}:")
        print(f"  t 统计量: {stats_data['t_statistic']:.6f}")
        print(f"  p 值: {stats_data['p_value']:.6e}")
        print(f"  显著性 (α=0.05): {'[OK] 是' if stats_data['significant_at_0.05'] else '[ERR] 否'}")
        print(f"  基准 MAE: {stats_data['mean_baseline_error']:.6f}")
        print(f"  核心集 MAE: {stats_data['mean_coreset_error']:.6f}")
        print(f"  误差增加: {stats_data['mean_error_difference']:.6f}")

    coreset_pairwise_tests = coreset_pairwise_tests

    print("\n" + "=" * 80)
    print("配对 t 检验 (标准化报告格式)")
    print("=" * 80)
    print(json.dumps(pairwise_report, indent=2, ensure_ascii=False))

    print("\n" + "=" * 80)
    print("配对 t 检验结果 (核心集 A/B/C 两两比较, 逐样本 MAE)")
    print("=" * 80)
    for key, stats_data in coreset_pairwise_tests.items():
        print(f"\n{stats_data['comparison']}:")
        print(f"  t 统计量: {stats_data['t_statistic']:.4f}")
        print(f"  p 值: {stats_data['p_value']:.2e}")
        print(f"  均值 MAE ({stats_data['comparison'].split(' vs ')[0]}): {stats_data['mean_mae_a']:.6f}")
        print(f"  均值 MAE ({stats_data['comparison'].split(' vs ')[1]}): {stats_data['mean_mae_b']:.6f}")
        print(f"  显著性 (α=0.05): {'是' if stats_data['significant_at_0.05'] else '否'}")
    
    # 计算样本效率评分（改进版）
    print("\n" + "=" * 80)
    print("样本效率评分分析 [改进版]")
    print("=" * 80)
    print("公式: R²保留比 / 样本减少比")
    print("含义: 每减少 1% 样本，R² 保留多少比例")
    print("-" * 80)
    
    baseline_r2 = results['baseline']['r2']
    
    efficiency_scores = {}
    
    for coreset_name in ['coreset_A', 'coreset_B', 'coreset_C']:
        coreset_ratio = results[coreset_name]['coreset_ratio']
        coreset_r2 = results[coreset_name]['r2']
        
        score = sample_efficiency_score(coreset_ratio, baseline_r2, coreset_r2)
        efficiency_scores[coreset_name] = {
            'sample_ratio': coreset_ratio,
            'r2_baseline': baseline_r2,
            'r2_coreset': coreset_r2,
            'r2_retention': coreset_r2 / baseline_r2,
            'efficiency_score': score,
        }
        
        print(f"\n{coreset_name}:")
        print(f"  样本保留率: {coreset_ratio:.1%}")
        print(f"  R² 基准: {baseline_r2:.6f}")
        print(f"  R² 核心集: {coreset_r2:.6f}")
        print(f"  R² 保留比: {coreset_r2/baseline_r2:.1%}")
        print(f"  效率评分: {score:.3f}")
        
        if score > 1.0:
            print(f"  [*] 高效：样本减少 {100*(1-coreset_ratio):.0f}% 时，R² 仅下降 {100*(1-coreset_r2/baseline_r2):.0f}%")
        elif score > 0.5:
            print(f"  ◐ 中等：样本减少超幅 > R² 下降幅度")
        else:
            print(f"  [ERR] 低效：R² 下降幅度 > 样本减少幅度 {100/score:.0f}% 倍")
    
    # 各维度分析
    print("\n" + "=" * 80)
    print("各维度误差详细分析")
    print("=" * 80)
    
    dim_stats_A = calculate_dimension_stats(y_test, y_pred_baseline, y_pred_A)
    dim_stats_B = calculate_dimension_stats(y_test, y_pred_baseline, y_pred_B)
    dim_stats_C = calculate_dimension_stats(y_test, y_pred_baseline, y_pred_C)
    
    print("\n【算法 B - 性能最优】\n")
    print(dim_stats_B.to_string(index=False))
    
    worst_dim_B = dim_stats_B.loc[dim_stats_B['relative_error_increase'].idxmax()]
    best_dim_B = dim_stats_B.loc[dim_stats_B['relative_error_increase'].idxmin()]
    
    print(f"\n最差维度: {worst_dim_B['dimension']} (增加 {worst_dim_B['relative_error_increase']:.1%})")
    print(f"最优维度: {best_dim_B['dimension']} (增加 {best_dim_B['relative_error_increase']:.1%})")
    
    # [4] 保存结果
    print("\n[4/4] 保存详细结果...\n")
    
    detailed_results = {
        'test_set': {
            'split_type': 'episode_level',
            'n_test_frames': len(X_test),
            'test_frame_indices': test_idx.tolist(),
        },
        'statistical_tests': statistical_results,
        'coreset_pairwise_tests': coreset_pairwise_tests,
        'pairwise_report': pairwise_report,
        'efficiency_scores': efficiency_scores,
        'dimension_analysis': {
            'coreset_A': dim_stats_A.to_dict('records'),
            'coreset_B': dim_stats_B.to_dict('records'),
            'coreset_C': dim_stats_C.to_dict('records'),
        },
    }
    
    with open('logs/statistical_analysis_results.json', 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print("[OK] 详细统计结果: logs/statistical_analysis_results.json")
    
    # 生成对比表格
    comparison_df = pd.DataFrame({
        '模型': ['基准', '算法A', '算法B', '算法C'],
        '样本数': [
            results['baseline']['coreset_size'],
            results['coreset_A']['coreset_size'],
            results['coreset_B']['coreset_size'],
            results['coreset_C']['coreset_size'],
        ],
        '保留率': [
            f"{results['baseline']['coreset_ratio']:.1%}",
            f"{results['coreset_A']['coreset_ratio']:.1%}",
            f"{results['coreset_B']['coreset_ratio']:.1%}",
            f"{results['coreset_C']['coreset_ratio']:.1%}",
        ],
        'MSE': [
            f"{results['baseline']['mse']:.6f}",
            f"{results['coreset_A']['mse']:.6f}",
            f"{results['coreset_B']['mse']:.6f}",
            f"{results['coreset_C']['mse']:.6f}",
        ],
        'MAE': [
            f"{results['baseline']['mae']:.6f}",
            f"{results['coreset_A']['mae']:.6f}",
            f"{results['coreset_B']['mae']:.6f}",
            f"{results['coreset_C']['mae']:.6f}",
        ],
        'R²': [
            f"{results['baseline']['r2']:.6f}",
            f"{results['coreset_A']['r2']:.6f}",
            f"{results['coreset_B']['r2']:.6f}",
            f"{results['coreset_C']['r2']:.6f}",
        ],
    })
    
    print("\n" + "=" * 80)
    print("模型性能对比总结")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    print()
    
    comparison_df.to_csv('logs/model_comparison_table.csv', index=False, encoding='utf-8-sig')
    print("[OK] 对比表格: logs/model_comparison_table.csv")
    
    print("\n" + "=" * 80)
    print("[OK] 统计分析完成！")
    print("=" * 80)
    print("\n生成的关键数据:")
    print(f"  R² 改进评分 (B 最优):")
    print(f"    - 基准 R²: {baseline_r2:.6f}")
    print(f"    - 核心集 B R²: {results['coreset_B']['r2']:.6f} (保留 {100*results['coreset_B']['r2']/baseline_r2:.1f}%)")
    print(f"    - 效率评分: {efficiency_scores['coreset_B']['efficiency_score']:.3f}")
    print()

if __name__ == '__main__':
    main()