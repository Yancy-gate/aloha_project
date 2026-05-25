"""
附录 B-15：算法 B 可视化（报告图 5 / 图 6）

功能:
  - 簇大小分布：每簇 train 帧总数 vs coreset 选中帧数
  - PCA 2D：train pool 覆盖 vs coreset B 覆盖
索引: coreset_B.npy 为全局 frame index，须经 index_utils.global_to_pool_index 映射。
输出: results/cluster_size_distribution_B.png, results/pca_2d_coverage_B.png
用法: python scripts/08_visualize_coreset_B.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from index_utils import global_to_pool_index
from plot_style import apply_plot_style, save_figure, COLORS

apply_plot_style()

N_CLUSTERS = 15  # 与 04_brain_inspired_selection.py 一致
RANDOM_STATE = 42
CLUSTER_FEATURE_DIM = 526  # 与 04 一致：仅用 visual + state 做聚类/PCA


def _ensure_train_features(data_dir, train_global):
    train_path = data_dir / "train_features.npy"
    if train_path.exists():
        train_X = np.load(train_path)
        if train_X.shape[0] != len(train_global):
            features = np.load(data_dir / "features" / "features.npy")
            train_X = features[train_global]
            np.save(train_path, train_X)
        return train_X
    features = np.load(data_dir / "features" / "features.npy")
    train_X = features[train_global]
    np.save(train_path, train_X)
    return train_X


def main():
    data_dir = Path("data")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    idx_npz = np.load(data_dir / "split_masks_or_indices.npz")
    train_global = idx_npz["train_frame_indices"]
    train_X = _ensure_train_features(data_dir, train_global)

    coreset_B_global = np.load(data_dir / "coreset_B.npy")
    coreset_B_pool = global_to_pool_index(coreset_B_global, train_global)
    print(f"[OK] mapped coreset B: {len(coreset_B_global)} global -> pool indices")

    train_cluster = train_X[:, :CLUSTER_FEATURE_DIM]
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_cluster)
    k = min(N_CLUSTERS, len(train_X))
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(train_scaled)

    total_per = np.bincount(labels, minlength=k)
    selected_labels = labels[coreset_B_pool]
    sel_per = np.bincount(selected_labels, minlength=k)

    # 图5: 簇大小分布
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(k)
    width = 0.38
    ax.bar(x - width / 2, total_per, width, label="Total frames in cluster", color=COLORS[4])
    ax.bar(x + width / 2, sel_per, width, label="Selected coreset frames", color=COLORS[3])
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Count")
    ax.set_title("Algorithm B: Cluster size distribution (total vs selected)")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    out1 = results_dir / "cluster_size_distribution_B.png"
    plt.tight_layout()
    save_figure(fig, out1)
    plt.close()
    print(f"[OK] wrote {out1}")

    # 图6: PCA 2D 覆盖（在标准化特征空间）
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2 = pca.fit_transform(train_scaled)  # 2D 投影基于 visual+state

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X2[:, 0], X2[:, 1], s=5, alpha=0.15, c="#888888", label="All train frames")
    ax.scatter(
        X2[coreset_B_pool, 0], X2[coreset_B_pool, 1],
        s=12, alpha=0.9, c="#d62728", label="Coreset B",
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Coverage visualization (PCA 2D): train pool vs coreset B")
    ax.legend(markerscale=2)
    ax.grid(True, alpha=0.2)
    out2 = results_dir / "pca_2d_coverage_B.png"
    plt.tight_layout()
    save_figure(fig, out2)
    plt.close()
    print(f"[OK] wrote {out2}")


if __name__ == "__main__":
    main()
