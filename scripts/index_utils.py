"""
全局 frame index 与 train pool 局部 index 互转（附录 B-05）

约定:
  - coreset_*.npy 保存的是「全局 frame index」（0~19999 范围内）
  - train pool 有 14000 帧，其全局索引列表来自 split_masks_or_indices.npz["train_frame_indices"]
  - 可视化 / 取 train_features 行时，必须先 global → pool 再索引

用法:
  pool_idx = global_to_pool_index(coreset_B, train_frame_indices)
  feats_sel = train_features[pool_idx]
"""

import numpy as np


def global_to_pool_index(global_indices, pool_global_indices):
    """
    全局 frame index → train pool 内行号（0~13999）。

    映射后执行 assert，确保 pool_global_indices[pool_idx] == global_indices。
    """
    pos = {int(g): i for i, g in enumerate(pool_global_indices)}
    out = []
    missing = []
    for g in global_indices:
        g = int(g)
        if g in pos:
            out.append(pos[g])
        else:
            missing.append(g)
    if missing:
        raise ValueError(
            f"Some indices not in pool: {missing[:10]} ... total_missing={len(missing)}"
        )
    return np.array(out, dtype=np.int64)


def pool_to_global_index(pool_indices, pool_global_indices):
    """pool 内位置 → 全局 frame index。"""
    pool_indices = np.asarray(pool_indices, dtype=np.int64)
    return np.asarray(pool_global_indices, dtype=np.int64)[pool_indices]
