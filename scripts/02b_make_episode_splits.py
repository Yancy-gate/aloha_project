"""
附录 B-03：Episode-level 数据划分

功能: 50 episodes 随机打乱（seed=42）→ test 8 / val 7 / train 35，再展开为帧级全局索引。
输出: data/splits_episode_level.json, data/split_masks_or_indices.npz
用法: python scripts/02b_make_episode_splits.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_split_utils import (
    DEFAULT_EPISODE_IDS_PATH,
    DEFAULT_INDICES_PATH,
    DEFAULT_SPLITS_PATH,
    frame_indices_from_episode_split,
    save_episode_splits,
)


def make_episode_splits(
    n_episodes=50,
    n_test=8,
    n_val=7,
    seed=42,
):
    """打乱 episodes 后: 前 n_test 为 test, 接着 n_val 为 val, 其余为 train。"""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n_episodes)

    test_episodes = sorted(shuffled[:n_test].tolist())
    val_episodes = sorted(shuffled[n_test:n_test + n_val].tolist())
    train_episodes = sorted(shuffled[n_test + n_val:].tolist())

    return {
        "seed": seed,
        "n_episodes": n_episodes,
        "n_test": n_test,
        "n_val": n_val,
        "train_episodes": train_episodes,
        "val_episodes": val_episodes,
        "test_episodes": test_episodes,
        # 兼容简写键名
        "train": train_episodes,
        "val": val_episodes,
        "test": test_episodes,
    }


def main():
    data_dir = Path("data")
    episode_path = data_dir / "episode_ids.npy"
    if not episode_path.exists():
        raise FileNotFoundError(
            f"找不到 {episode_path}，请先运行 scripts/02_extract_features.py"
        )

    episode_ids = np.load(episode_path)
    n_episodes = len(np.unique(episode_ids))
    splits = make_episode_splits(n_episodes=n_episodes)

    save_episode_splits(
        splits,
        episode_ids,
        splits_path=data_dir / "splits_episode_level.json",
        indices_path=data_dir / "split_masks_or_indices.npz",
    )

    train_idx, val_idx, test_idx = frame_indices_from_episode_split(episode_ids, splits)
    print("Episode splits saved:")
    print(f"  train: {len(splits['train_episodes'])} episodes -> {len(train_idx)} frames")
    print(f"  val:   {len(splits['val_episodes'])} episodes -> {len(val_idx)} frames")
    print(f"  test:  {len(splits['test_episodes'])} episodes -> {len(test_idx)} frames")
    print(f"  json:  {DEFAULT_SPLITS_PATH}")
    print(f"  npz:   {DEFAULT_INDICES_PATH}")


if __name__ == "__main__":
    main()
