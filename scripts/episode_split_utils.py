"""
Episode-level 数据划分与 baseline 采样工具（附录 B-04）

功能:
  - 加载 train/val/test 的 frame 级全局索引
  - 构造 episode 内相邻帧动作差分（算法 A/C）
  - 从 train episode 池中随机抽 10% episodes 作为 baseline 训练集

默认路径见 DEFAULT_*_PATH 常量。
"""

import json
from pathlib import Path

import numpy as np

DEFAULT_INDICES_PATH = "data/split_masks_or_indices.npz"
DEFAULT_SPLITS_PATH = "data/splits_episode_level.json"
DEFAULT_EPISODE_IDS_PATH = "data/episode_ids.npy"
DEFAULT_FRAME_IDS_PATH = "data/frame_ids_in_episode.npy"
DEFAULT_TIMESTEP_IDS_PATH = "data/timestep_ids.npy"
BASELINE_EPISODES_PATH = "data/baseline_train_episode_ids.json"
BASELINE_FRAMES_PATH = "data/baseline_train_frame_indices.npy"


def normalize_splits(splits):
    """统一 train/val/test episode 键名。"""
    train = splits.get("train_episodes", splits.get("train", []))
    val = splits.get("val_episodes", splits.get("val", []))
    test = splits.get("test_episodes", splits.get("test", []))
    return {
        **splits,
        "train_episodes": list(train),
        "val_episodes": list(val),
        "test_episodes": list(test),
    }


def load_episode_split_indices(path=DEFAULT_INDICES_PATH):
    idx = np.load(path)
    return {
        "train": idx["train_frame_indices"],
        "val": idx["val_frame_indices"],
        "test": idx["test_frame_indices"],
    }


def load_episode_splits(path=DEFAULT_SPLITS_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return normalize_splits(json.load(f))


def load_episode_ids(path=DEFAULT_EPISODE_IDS_PATH):
    return np.load(path)


def load_timestep_ids(path=None):
    """加载 episode 内时间步索引 (timestep_ids 或 frame_ids_in_episode)。"""
    if path is not None:
        return np.load(path)
    p = Path(DEFAULT_TIMESTEP_IDS_PATH)
    if p.exists():
        return np.load(p)
    return np.load(DEFAULT_FRAME_IDS_PATH)


def frame_indices_from_episode_split(episode_ids, splits):
    splits = normalize_splits(splits)
    train_ep = set(splits["train_episodes"])
    val_ep = set(splits["val_episodes"])
    test_ep = set(splits["test_episodes"])

    train_frame_indices = np.where(np.isin(episode_ids, list(train_ep)))[0]
    val_frame_indices = np.where(np.isin(episode_ids, list(val_ep)))[0]
    test_frame_indices = np.where(np.isin(episode_ids, list(test_ep)))[0]
    return train_frame_indices, val_frame_indices, test_frame_indices


def save_episode_splits(
    splits,
    episode_ids,
    splits_path=DEFAULT_SPLITS_PATH,
    indices_path=DEFAULT_INDICES_PATH,
):
    splits = normalize_splits(splits)
    splits_path = Path(splits_path)
    indices_path = Path(indices_path)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    train_idx, val_idx, test_idx = frame_indices_from_episode_split(episode_ids, splits)
    np.savez(
        str(indices_path),
        train_frame_indices=train_idx.astype(np.int64),
        val_frame_indices=val_idx.astype(np.int64),
        test_frame_indices=test_idx.astype(np.int64),
    )


def get_episode_level_arrays(features, actions, indices=None):
    if indices is None:
        indices = load_episode_split_indices()
    return (
        features[indices["train"]],
        actions[indices["train"]],
        features[indices["val"]],
        actions[indices["val"]],
        features[indices["test"]],
        actions[indices["test"]],
        indices["test"],
    )


def sample_baseline_train_episodes(
    train_episodes,
    ratio=0.1,
    seed=42,
    save_paths=True,
):
    """从 train episodes 中随机抽 10% episodes 作为 baseline 训练集。"""
    rng = np.random.default_rng(seed)
    train_eps = np.array(sorted(train_episodes))
    k = max(1, int(round(ratio * len(train_eps))))
    chosen = sorted(rng.choice(train_eps, size=k, replace=False).tolist())

    result = {
        "seed": seed,
        "ratio": ratio,
        "n_train_episodes_total": len(train_eps),
        "n_baseline_episodes": len(chosen),
        "baseline_episode_ids": chosen,
    }

    if save_paths:
        Path(BASELINE_EPISODES_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(BASELINE_EPISODES_PATH, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def baseline_train_frame_indices(baseline_episode_ids, episode_ids, save=True):
    idx = np.where(np.isin(episode_ids, baseline_episode_ids))[0]
    if save:
        np.save(BASELINE_FRAMES_PATH, idx.astype(np.int64))
    return idx


def build_per_frame_deltas(actions, episode_ids, timestep_ids, episode_list):
    """
    按 episode 内时间顺序计算相邻动作差分，写入与 actions 等长的数组。
    每 episode 首帧 delta=0；其余帧 delta=||a_t - a_{t-1}||（同 episode 内）。
    """
    n = len(actions)
    deltas = np.zeros(n, dtype=np.float64)
    for ep in episode_list:
        mask = episode_ids == ep
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(timestep_ids[idx])
        idx = idx[order]
        if len(idx) < 2:
            continue
        ep_diffs = np.linalg.norm(np.diff(actions[idx], axis=0), axis=1)
        deltas[idx[1:]] = ep_diffs
    return deltas


def compute_action_differences_within_episodes(
    actions,
    episode_ids,
    episode_list=None,
    frame_indices=None,
    timestep_ids=None,
):
    actions = np.asarray(actions)
    episode_ids = np.asarray(episode_ids)
    if timestep_ids is None:
        timestep_ids = load_timestep_ids()

    if episode_list is None:
        episode_list = np.unique(episode_ids)

    if frame_indices is not None:
        diffs = np.full(len(frame_indices), np.nan, dtype=np.float64)
        index_map = {idx: pos for pos, idx in enumerate(frame_indices)}
        all_deltas = build_per_frame_deltas(actions, episode_ids, timestep_ids, episode_list)
        for gidx, pos in index_map.items():
            if all_deltas[gidx] > 0 or (episode_ids[gidx] in episode_list):
                diffs[pos] = all_deltas[gidx]
        return diffs

    return build_per_frame_deltas(actions, episode_ids, timestep_ids, episode_list)


def build_episode_aware_keep_mask(
    actions,
    episode_ids,
    theta,
    episode_list=None,
    candidate_indices=None,
    timestep_ids=None,
):
    """算法 A/C：episode 内差分 >= theta 则保留；每 episode 首帧保留。"""
    n_samples = len(actions)
    keep_mask = np.zeros(n_samples, dtype=bool)
    if timestep_ids is None:
        timestep_ids = load_timestep_ids()

    if episode_list is None:
        episode_list = np.unique(episode_ids)

    deltas = build_per_frame_deltas(actions, episode_ids, timestep_ids, episode_list)

    if candidate_indices is not None:
        keep_mask[candidate_indices] = False
        for gidx in candidate_indices:
            if deltas[gidx] >= theta or _is_episode_first_frame(gidx, episode_ids, timestep_ids):
                keep_mask[gidx] = True
        return keep_mask

    for ep in episode_list:
        idx = np.where(episode_ids == ep)[0]
        if len(idx) == 0:
            continue
        order = np.argsort(timestep_ids[idx])
        idx = idx[order]
        keep_mask[idx[0]] = True
        if len(idx) > 1:
            keep_mask[idx[1:]] = deltas[idx[1:]] >= theta
    return keep_mask


def _is_episode_first_frame(gidx, episode_ids, timestep_ids):
    ep = episode_ids[gidx]
    ep_idx = np.where(episode_ids == ep)[0]
    return gidx == ep_idx[np.argmin(timestep_ids[ep_idx])]


def coreset_train_val_indices(coreset_indices, split_indices=None):
    """兼容旧逻辑；新方案下 coreset 仅含 train 帧，val 应使用 val split 全量。"""
    if split_indices is None:
        split_indices = load_episode_split_indices()
    train_idx = np.intersect1d(coreset_indices, split_indices["train"])
    val_idx = np.intersect1d(coreset_indices, split_indices["val"])
    return train_idx, val_idx
