"""
附录 B-02：离线特征提取（ResNet-18 视觉 + 本体状态 + 任务语言嵌入）

功能: 按 episode 顺序遍历 LeRobot 数据，提取 540 维特征与 14 维动作，保留轨迹元数据。
      [0:512]   冻结 ResNet-18 在 top 相机图像上的特征
      [512:526] observation.state（14 维机械臂状态）
      [526:540] 固定任务文本 "transfer cube" 的确定性语言嵌入

输入: HuggingFace 数据集 lerobot/aloha_sim_transfer_cube_human（视频在 videos/observation.images.top/）
输出:
  data/features/features.npy, actions.npy
  data/episode_ids.npy, timestep_ids.npy, frame_ids_in_episode.npy

依赖: torch, torchvision, Pillow, imageio, imageio-ffmpeg, av, huggingface_hub, pandas

用法: python scripts/02_extract_features.py
后续: python scripts/02b_make_episode_splits.py
"""

import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import models
from tqdm import tqdm

# ── 图像字段候选（LeRobot / HuggingFace 常见命名）────────────────────────
IMAGE_KEYS = (
    "observation.images.top",
    "observation.image",
    "observation.images.cam_high",
)

REPO_ID = "lerobot/aloha_sim_transfer_cube_human"
VIDEO_KEY = "observation.images.top"
BATCH_SIZE = 64

TASK_TEXT = "transfer cube"
VISUAL_FEATURE_DIM = 512
STATE_DIM = 14
LANG_EMBED_DIM = 14
TOTAL_FEATURE_DIM = VISUAL_FEATURE_DIM + STATE_DIM + LANG_EMBED_DIM


def make_fixed_text_embedding(text: str, dim: int = LANG_EMBED_DIM) -> np.ndarray:
    """
    将任务指令转为固定长度、可复现的文本嵌入（SHA-256 hash，无额外 NLP 依赖）。
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
    if dim > len(values):
        repeat_times = int(np.ceil(dim / len(values)))
        values = np.tile(values, repeat_times)
    values = values[:dim]
    values = values / 127.5 - 1.0
    return values.astype(np.float32)


def build_multimodal_feature(
    visual_feature: np.ndarray,
    state: np.ndarray,
    language_embedding: np.ndarray,
) -> np.ndarray:
    """拼接视觉特征、本体状态与语言嵌入，并校验总维度。"""
    visual_feature = visual_feature.astype(np.float32)
    state = state.astype(np.float32).reshape(-1)
    language_embedding = language_embedding.astype(np.float32).reshape(-1)

    combined_feature = np.concatenate(
        [visual_feature, state, language_embedding],
        axis=0,
    )
    assert combined_feature.shape[0] == TOTAL_FEATURE_DIM, (
        f"Feature dimension mismatch: got {combined_feature.shape[0]}, "
        f"expected {TOTAL_FEATURE_DIM}"
    )
    return combined_feature


def save_feature_meta():
    """保存特征布局元信息，供报告与复现引用。"""
    Path("logs").mkdir(parents=True, exist_ok=True)
    feature_meta = {
        "task_text": TASK_TEXT,
        "visual_feature_dim": VISUAL_FEATURE_DIM,
        "state_dim": STATE_DIM,
        "language_embedding_dim": LANG_EMBED_DIM,
        "total_feature_dim": TOTAL_FEATURE_DIM,
        "feature_layout": [
            f"visual_feature[0:{VISUAL_FEATURE_DIM}]",
            f"state[{VISUAL_FEATURE_DIM}:{VISUAL_FEATURE_DIM + STATE_DIM}]",
            f"language_embedding[{VISUAL_FEATURE_DIM + STATE_DIM}:{TOTAL_FEATURE_DIM}]",
        ],
        "language_embedding_method": "deterministic_sha256_hash_embedding",
    }
    with open("logs/feature_meta.json", "w", encoding="utf-8") as f:
        json.dump(feature_meta, f, ensure_ascii=False, indent=2)


def _init_resnet(device):
    """加载 ImageNet 预训练 ResNet-18，去掉 fc，输出 512 维；权重冻结。"""
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet.eval()
    resnet.to(device)
    for param in resnet.parameters():
        param.requires_grad = False

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return resnet, transform


def _to_pil(img_raw):
    """HuggingFace / numpy / PIL / CHW tensor → PIL RGB。"""
    if img_raw is None:
        return None
    if isinstance(img_raw, Image.Image):
        return img_raw.convert("RGB")
    if isinstance(img_raw, torch.Tensor):
        t = img_raw.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3):
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            t = t.float()
            if t.max() <= 1.0:
                arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            else:
                arr = t.permute(1, 2, 0).numpy().astype(np.uint8)
            return Image.fromarray(arr)
        if t.ndim == 3 and t.shape[2] == 3:
            return Image.fromarray(t.numpy().astype(np.uint8))
    arr = np.asarray(img_raw)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr.astype(np.uint8))


def _resolve_image_from_sample(sample):
    """从单条 sample 中取图像；返回 PIL 或 None。"""
    for key in IMAGE_KEYS:
        if key in sample:
            return _to_pil(sample[key])
    obs = sample.get("observation")
    if isinstance(obs, dict):
        for key in IMAGE_KEYS:
            short = key.split(".")[-1] if "." in key else key
            if key in obs:
                return _to_pil(obs[key])
            if short in obs:
                return _to_pil(obs[short])
    return None


def extract_visual_features_batch(pil_images, model, transform, device, batch_size=BATCH_SIZE):
    """批量 ResNet-18 前向，返回 (N, 512) float32。"""
    if not pil_images:
        return np.zeros((0, 512), dtype=np.float32)

    feats = []
    for i in range(0, len(pil_images), batch_size):
        batch = pil_images[i : i + batch_size]
        tensors = torch.stack([transform(img) for img in batch]).to(device)
        with torch.no_grad():
            out = model(tensors).cpu().numpy()
        feats.append(out.astype(np.float32))
    return np.concatenate(feats, axis=0)


def _load_episode_video_index(repo_id=REPO_ID):
    """读取 meta/episodes，得到每个 episode 在整段视频中的起始全局帧号。"""
    ep_path = hf_hub_download(
        repo_id, "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset"
    )
    df = pd.read_parquet(ep_path)
    index = {}
    for _, row in df.iterrows():
        ep = int(row["episode_index"])
        index[ep] = {
            "dataset_from_index": int(row["dataset_from_index"]),
            "length": int(row["length"]),
            "video_chunk": int(row[f"videos/{VIDEO_KEY}/chunk_index"]),
            "video_file": int(row[f"videos/{VIDEO_KEY}/file_index"]),
        }
    return index


def _video_local_path(repo_id, chunk_idx, file_idx):
    rel = f"videos/{VIDEO_KEY}/chunk-{chunk_idx:03d}/file-{file_idx:03d}.mp4"
    return hf_hub_download(repo_id, rel, repo_type="dataset")


def _read_video_frames(video_path, start_idx, n_frames):
    """从 mp4 读取连续 n_frames 帧（RGB uint8 HWC）。"""
    reader = imageio.get_reader(video_path, "ffmpeg")
    frames = []
    try:
        for i in range(start_idx, start_idx + n_frames):
            frames.append(reader.get_data(i))
    finally:
        reader.close()
    return frames


def _try_lerobot_dataset(repo_id):
    """若已安装 lerobot，可直接按帧读取图像（无需手动解码 mp4）。"""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return None
    return LeRobotDataset(repo_id)


def _group_samples_by_episode(train_dataset):
    """将 HuggingFace 扁平样本按 episode_index 分组并按 frame_index 排序。"""
    episodes = defaultdict(list)
    for sample in train_dataset:
        ep_id = int(sample["episode_index"])
        episodes[ep_id].append(sample)
    for ep_id in episodes:
        episodes[ep_id].sort(key=lambda s: int(s["frame_index"]))
    return episodes


def save_episode_arrays(data_dir, episode_ids, timestep_ids):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "episode_ids.npy", episode_ids.astype(np.int32))
    np.save(data_dir / "timestep_ids.npy", timestep_ids.astype(np.int32))
    np.save(data_dir / "frame_ids_in_episode.npy", timestep_ids.astype(np.int32))


def validate_episode_arrays(episode_ids, timestep_ids):
    n_frames = len(episode_ids)
    assert len(timestep_ids) == n_frames
    n_episodes = int(episode_ids.max()) + 1
    for ep in range(n_episodes):
        mask = episode_ids == ep
        ts = timestep_ids[mask]
        assert len(ts) > 0, f"episode {ep} 无帧"
        assert ts.min() == 0 and ts.max() == len(ts) - 1
        assert len(np.unique(ts)) == len(ts)


def _validate_features(features):
    """确认前 512 维为真实 ResNet 特征而非随机噪声。"""
    vis = features[:, :512]
    print(f"  视觉特征 std (前512维): {vis.std():.4f}  (随机噪声约 0.1)")
    print(f"  视觉特征 mean: {vis.mean():.4f}")
    if vis.std() < 0.2:
        print("  [WARN] std 偏小，请检查图像是否成功加载")
    assert features.shape[1] == TOTAL_FEATURE_DIM, (
        f"期望 {TOTAL_FEATURE_DIM} 维，得到 {features.shape[1]}"
    )


def extract_features():
    print("=" * 70)
    print("ALOHA 数据集特征提取 (ResNet-18 + state + language, episode 顺序保留)")
    print("=" * 70)

    features_dir = Path("data/features")
    data_dir = Path("data")

    if features_dir.exists():
        print("\n[准备] 清理旧 features 目录...")
        shutil.rmtree(str(features_dir), ignore_errors=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    # RTX 50 系等新 GPU 可能与当前 PyTorch 不兼容，可设 FORCE_CPU=1
    force_cpu = os.environ.get("FORCE_CPU", "").lower() in ("1", "true", "yes")
    device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"\n[1/5] 初始化 ResNet-18 (device={device})...")
    resnet, transform = _init_resnet(device)
    print("[OK] ResNet-18 loaded (frozen, 512-d visual features)")

    print("\n[2/5] 加载 ALOHA 数据集...")
    lerobot_ds = _try_lerobot_dataset(REPO_ID)
    if lerobot_ds is not None:
        print("[OK] Using LeRobotDataset (with images)")
        train_dataset = lerobot_ds
        use_video_file = False
    else:
        print("[OK] Using HuggingFace datasets + mp4 decode (imageio-ffmpeg / av)")
        train_dataset = load_dataset(REPO_ID)["train"]
        use_video_file = True
        episode_video_index = _load_episode_video_index(REPO_ID)
        video_path = _video_local_path(REPO_ID, 0, 0)
        print(f"  视频: {VIDEO_KEY}")

    episodes = _group_samples_by_episode(train_dataset)
    num_episodes = len(episodes)
    n_frames = sum(len(v) for v in episodes.values())
    print(f"[OK] {num_episodes} episodes, {n_frames:,} frames")

    language_embedding = make_fixed_text_embedding(TASK_TEXT, LANG_EMBED_DIM)
    print(f"\n[语言] 任务文本: {TASK_TEXT}")
    print(f"  语言嵌入 shape: {language_embedding.shape}")

    print("\n[3/5] 按 episode 提取特征（批量 ResNet）...")
    start_time = time.time()

    all_features, all_actions = [], []
    all_episode_ids, all_timestep_ids = [], []

    for ep_id in tqdm(sorted(episodes.keys()), desc="Episodes"):
        samples = episodes[ep_id]

        if use_video_file:
            meta = episode_video_index[ep_id]
            rgb_frames = _read_video_frames(
                video_path, meta["dataset_from_index"], meta["length"]
            )
            if len(rgb_frames) != len(samples):
                raise ValueError(
                    f"episode {ep_id}: video frames {len(rgb_frames)} != samples {len(samples)}"
                )
            pil_images = [Image.fromarray(f).convert("RGB") for f in rgb_frames]
            visual_feats = extract_visual_features_batch(
                pil_images, resnet, transform, device
            )
        else:
            pil_images = []
            for sample in samples:
                img = _resolve_image_from_sample(sample)
                if img is None:
                    pil_images.append(Image.new("RGB", (224, 224), color=0))
                else:
                    pil_images.append(img)
            visual_feats = extract_visual_features_batch(
                pil_images, resnet, transform, device
            )

        for i, sample in enumerate(samples):
            state_raw = sample["observation.state"]
            if isinstance(state_raw, torch.Tensor):
                state = state_raw.detach().cpu().numpy().astype(np.float32).reshape(-1)
            else:
                state = np.array(state_raw, dtype=np.float32).reshape(-1)
            if state.shape[0] != 14:
                state = np.array(sample.get("observation", {}).get("state", state), dtype=np.float32).reshape(-1)

            action_raw = sample["action"]
            if isinstance(action_raw, torch.Tensor):
                action = action_raw.detach().cpu().numpy().astype(np.float32).reshape(-1)
            else:
                action = action_raw if isinstance(action_raw, np.ndarray) else np.array(action_raw, dtype=np.float32)
                action = np.asarray(action, dtype=np.float32).reshape(-1)
            t = int(sample["frame_index"])

            visual_feat = visual_feats[i]
            feat = build_multimodal_feature(visual_feat, state, language_embedding)

            all_features.append(feat)
            all_actions.append(action)
            all_episode_ids.append(ep_id)
            all_timestep_ids.append(t)

    elapsed = time.time() - start_time
    features = np.array(all_features, dtype=np.float32)
    actions = np.array(all_actions, dtype=np.float32)
    episode_ids = np.array(all_episode_ids, dtype=np.int32)
    timestep_ids = np.array(all_timestep_ids, dtype=np.int32)

    print(f"\n[OK] Extraction done ({elapsed:.1f}s): features={features.shape}, actions={actions.shape}")
    _validate_features(features)

    print("\n[4/5] 保存特征...")
    np.save(features_dir / "features.npy", features)
    np.save(features_dir / "actions.npy", actions)

    print("\n[5/5] 保存 episode 元数据...")
    save_episode_arrays(data_dir, episode_ids, timestep_ids)
    validate_episode_arrays(episode_ids, timestep_ids)
    print("  episode_ids.npy, timestep_ids.npy, frame_ids_in_episode.npy")

    save_feature_meta()
    print("  logs/feature_meta.json")

    print("\n下一步: python scripts/02b_make_episode_splits.py")
    print("=" * 70)


def extract_episode_metadata_only(data_dir="data"):
    print("=" * 70)
    print("补齐 episode 元数据 (不重新提取特征)")
    print("=" * 70)

    features_path = Path(data_dir) / "features" / "features.npy"
    if not features_path.exists():
        raise FileNotFoundError(f"找不到 {features_path}")

    n_frames = len(np.load(features_path, mmap_mode="r"))
    train_dataset = load_dataset(REPO_ID)["train"]
    if len(train_dataset) != n_frames:
        raise ValueError(f"帧数不一致: dataset={len(train_dataset)}, features={n_frames}")

    episode_ids = np.empty(n_frames, dtype=np.int32)
    timestep_ids = np.empty(n_frames, dtype=np.int32)
    for i, sample in enumerate(tqdm(train_dataset, total=n_frames, desc="Metadata")):
        episode_ids[i] = sample["episode_index"]
        timestep_ids[i] = sample["frame_index"]

    save_episode_arrays(data_dir, episode_ids, timestep_ids)
    validate_episode_arrays(episode_ids, timestep_ids)
    print("\n下一步: python scripts/02b_make_episode_splits.py")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--metadata-only":
        extract_episode_metadata_only()
    else:
        extract_features()
