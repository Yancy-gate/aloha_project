"""
附录 B-07：脑启发核心集选择（A / B / C）

功能:
  - A: episode 内动作差分，去除时序冗余帧
  - B: train 池上 K-means(k=15) + 每簇均衡采样（多样性）
  - C: episode 感知过滤后再聚类（混合策略）
输入: data/features/features.npy, episode 划分与元数据
输出: data/coreset_A/B/C.npy（各 1400 个全局 frame index）
用法: python scripts/04_brain_inspired_selection.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_split_utils import (
    load_episode_ids,
    load_episode_splits,
    load_episode_split_indices,
    load_timestep_ids,
    build_per_frame_deltas,
    build_episode_aware_keep_mask,
)

# 核心集聚类仅用视觉 + 本体状态；语言嵌入对所有帧相同，不提供距离信息。
CLUSTER_FEATURE_DIM = 526  # 512 visual + 14 state


def load_data():
    features = np.load("data/features/features.npy").astype(np.float32)
    actions = np.load("data/features/actions.npy").astype(np.float32)
    return features, actions


def save_coreset(indices, save_path, algorithm_name, pool_size):
    np.save(save_path, indices)
    print(f"[OK] {algorithm_name}: {len(indices)} frames ({100*len(indices)/pool_size:.1f}% of train pool)")
    return indices


def _cluster_sample(features, global_indices, target_size, n_clusters=15):
    """
    算法 B/C 共用：在 global_indices 子集上聚类，每簇取距中心最近的帧，凑满 target_size。
    返回值为全局 frame index（非 pool 内局部下标）。
    """
    if len(global_indices) <= target_size:
        return np.sort(global_indices)

    pool_features = features[global_indices]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(pool_features)
    k = min(n_clusters, len(global_indices))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled)

    per_cluster = target_size // k
    remainder = target_size % k
    selected_local = []
    for cid in range(k):
        cidx = np.where(labels == cid)[0]
        if len(cidx) == 0:
            continue
        n_pick = per_cluster + (1 if cid < remainder else 0)
        if len(cidx) <= n_pick:
            selected_local.extend(cidx.tolist())
        else:
            pick = np.linspace(0, len(cidx) - 1, n_pick, dtype=int)
            selected_local.extend(cidx[pick].tolist())

    selected_local = list(dict.fromkeys(selected_local))  # 去重且保序
    if len(selected_local) < target_size:
        remaining = [i for i in range(len(global_indices)) if i not in set(selected_local)]
        need = target_size - len(selected_local)
        if remaining:
            rng = np.random.default_rng(42)
            extra = rng.choice(remaining, size=min(need, len(remaining)), replace=False).tolist()
            selected_local.extend(extra)

    selected_local = selected_local[:target_size]
    return np.sort(global_indices[np.array(selected_local)])


def algorithm_a_temporal_redundancy(
    features, actions, episode_ids, timestep_ids,
    train_frame_indices, train_episodes, target_size,
):
    print("\n" + "=" * 70)
    print("算法 A: episode 内时序冗余过滤 (train 帧池)")
    print("=" * 70)

    train_deltas = build_per_frame_deltas(actions, episode_ids, timestep_ids, train_episodes)
    train_delta_vals = train_deltas[train_frame_indices]
    train_delta_vals = train_delta_vals[train_delta_vals > 0]

    theta = np.percentile(train_delta_vals, 90)
    print(f"  阈值 theta (train 池差分 90%): {theta:.6f}")

    keep = build_episode_aware_keep_mask(
        actions, episode_ids, theta,
        episode_list=train_episodes,
        candidate_indices=train_frame_indices,
        timestep_ids=timestep_ids,
    )
    retained = np.where(keep)[0]

    if len(retained) > target_size:
        rng = np.random.default_rng(42)
        retained = np.sort(rng.choice(retained, size=target_size, replace=False))

    print(f"  目标: {target_size}, 实际: {len(retained)}")
    return retained


def algorithm_b_clustering_diversity(features, train_frame_indices, target_size, n_clusters=15):
    print("\n" + "=" * 70)
    print("算法 B: train 帧池聚类多样性")
    print("=" * 70)
    cluster_features = features[:, :CLUSTER_FEATURE_DIM]
    retained = _cluster_sample(cluster_features, train_frame_indices, target_size, n_clusters)
    print(f"  目标: {target_size}, 实际: {len(retained)}")
    return retained


def algorithm_c_hybrid(
    features, actions, episode_ids, timestep_ids,
    train_frame_indices, train_episodes, target_size, n_clusters=15,
):
    print("\n" + "=" * 70)
    print("算法 C: episode 内过滤 + 聚类 (严格 10%)")
    print("=" * 70)

    train_deltas = build_per_frame_deltas(actions, episode_ids, timestep_ids, train_episodes)
    train_delta_vals = train_deltas[train_frame_indices]
    train_delta_vals = train_delta_vals[train_delta_vals > 0]
    theta = np.percentile(train_delta_vals, 90)

    keep = build_episode_aware_keep_mask(
        actions, episode_ids, theta,
        episode_list=train_episodes,
        candidate_indices=train_frame_indices,
        timestep_ids=timestep_ids,
    )
    filtered = np.where(keep)[0]
    print(f"  时序过滤后: {len(filtered)} / {len(train_frame_indices)} (train 池)")

    cluster_features = features[:, :CLUSTER_FEATURE_DIM]
    retained = _cluster_sample(cluster_features, filtered, target_size, n_clusters)
    print(f"  目标: {target_size}, 实际: {len(retained)}")
    return retained


def main():
    print("=" * 70)
    print("ALOHA 核心集选择 (episode-level train 池)")
    print("=" * 70)

    Path("data").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    features, actions = load_data()
    episode_ids = load_episode_ids()
    timestep_ids = load_timestep_ids()
    splits = load_episode_splits()
    split_idx = load_episode_split_indices()
    train_episodes = splits["train_episodes"]
    train_frame_indices = split_idx["train"]

    target_size = max(1, int(round(0.1 * len(train_frame_indices))))
    print(f"\nTrain 帧池: {len(train_frame_indices)} frames, 目标 coreset: {target_size} (10%)")

    t0 = time.time()
    indices_a = algorithm_a_temporal_redundancy(
        features, actions, episode_ids, timestep_ids,
        train_frame_indices, train_episodes, target_size,
    )
    save_coreset(indices_a, "data/coreset_A.npy", "A", len(train_frame_indices))
    elapsed_a = time.time() - t0

    t0 = time.time()
    indices_b = algorithm_b_clustering_diversity(features, train_frame_indices, target_size)
    save_coreset(indices_b, "data/coreset_B.npy", "B", len(train_frame_indices))
    np.save("data/coreset_B_frame_indices.npy", indices_b)
    elapsed_b = time.time() - t0

    t0 = time.time()
    indices_c = algorithm_c_hybrid(
        features, actions, episode_ids, timestep_ids,
        train_frame_indices, train_episodes, target_size,
    )
    save_coreset(indices_c, "data/coreset_C.npy", "C", len(train_frame_indices))
    elapsed_c = time.time() - t0

    summary = {
        "train_pool_frames": len(train_frame_indices),
        "target_size_10pct": target_size,
        "algorithm_A": {"size": int(len(indices_a)), "time": elapsed_a},
        "algorithm_B": {"size": int(len(indices_b)), "time": elapsed_b},
        "algorithm_C": {"size": int(len(indices_c)), "time": elapsed_c},
    }
    with open("logs/coreset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("[OK] 核心集已生成 (仅含 train episode 帧)")
    print("=" * 70)


if __name__ == "__main__":
    main()
