"""论文 Ours/UOT 的跨场景联合数据加载器。

BC 分支保持标准多数据集 loader。UOT 分支将所有参与数据集的帧作为锚点，从无向 DTW
数据集对分片中选择轨迹候选，并读取 DTW 对齐的另一个数据集帧。
"""

# ruff: noqa: RUF002, RUF003

from __future__ import annotations

from collections import OrderedDict
import gzip
import json
from pathlib import Path
import sqlite3
import zlib

import jax
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
from openpi.training.multi_data_loader import MultiDataLoaderImpl
from openpi.training.multi_data_loader import create_multi_data_loader


def _canonical(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _read_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _current_frame(column: np.ndarray, *, expected_dim: int, key: str) -> np.ndarray:
    column = np.asarray(column, dtype=np.float32)
    if column.ndim >= 3:
        column = column[:, -1]
    column = column.reshape(len(column), -1)
    if column.shape[-1] != expected_dim:
        raise ValueError(f"{key} must end in {expected_dim} values, got {column.shape}")
    return column


def _normalize(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), eps)


def _rot6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    first = _normalize(rotation_6d[..., :3])
    second = rotation_6d[..., 3:]
    second = _normalize(second - np.sum(first * second, axis=-1, keepdims=True) * first)
    third = np.cross(first, second, axis=-1)
    return np.stack((first, second, third), axis=-2)


def _build_state_labels(raw_dataset, state_keys: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Build current-frame SE(3)+gripper labels, rebased to each episode's first frame."""
    episode_indices = np.asarray(raw_dataset.hf_dataset["episode_index"]).reshape(-1)
    frame_indices = np.asarray(raw_dataset.hf_dataset["frame_index"]).reshape(-1)
    positions = [
        _current_frame(np.asarray(raw_dataset.hf_dataset[key]), expected_dim=3, key=key)
        for key in state_keys["translation"]
    ]
    rotations = [
        _current_frame(np.asarray(raw_dataset.hf_dataset[key]), expected_dim=6, key=key)
        for key in state_keys["rotation"]
    ]
    grippers = [
        _current_frame(np.asarray(raw_dataset.hf_dataset[key]), expected_dim=1, key=key)
        for key in state_keys["gripper"]
    ]
    labels = {
        "translation": np.empty((len(episode_indices), 3 * len(positions)), dtype=np.float32),
        "rotation": np.empty((len(episode_indices), 9 * len(rotations)), dtype=np.float32),
        "gripper": np.empty((len(episode_indices), len(grippers)), dtype=np.float32),
    }
    for episode_id in np.unique(episode_indices):
        indices = np.flatnonzero(episode_indices == episode_id)
        indices = indices[np.argsort(frame_indices[indices])]
        translation_parts = []
        rotation_parts = []
        gripper_parts = []
        for position, rotation, gripper in zip(positions, rotations, grippers, strict=True):
            episode_position = position[indices]
            episode_rotation = _rot6d_to_matrix(rotation[indices])
            initial_rotation_inverse = episode_rotation[0].T
            relative_rotation = np.einsum("ij,tjk->tik", initial_rotation_inverse, episode_rotation)
            relative_translation = np.einsum(
                "ij,tj->ti", initial_rotation_inverse, episode_position - episode_position[0]
            )
            translation_parts.append(relative_translation)
            rotation_parts.append(relative_rotation.reshape(len(indices), 9))
            gripper_parts.append(gripper[indices])
        labels["translation"][indices] = np.concatenate(translation_parts, axis=-1)
        labels["rotation"][indices] = np.concatenate(rotation_parts, axis=-1)
        labels["gripper"][indices] = np.concatenate(gripper_parts, axis=-1)
    return labels


class DTWPairedDataset(torch.utils.data.Dataset):
    """从无向 DTW 分片读取成对帧，保持旧训练接口的 source/target 返回形式。"""

    def __init__(
        self,
        datasets: list[torch.utils.data.Dataset],
        data_configs: list[_config.DataConfig],
        pair_info_dir: str,
        *,
        distance_cutoff: float,
        distance_sharpness: float,
        temporal_window: int,
    ):
        self._pair_info_dir = Path(pair_info_dir)
        self._manifest = _read_json(self._pair_info_dir / "manifest.json")
        if self._manifest.get("schema_version") != 3:
            raise ValueError("Unsupported DTW manifest schema; regenerate it with precompute_dtw_pairs.py")
        if self._manifest.get("pairing") != "undirected_dataset_pairs":
            raise ValueError("DTW manifest does not describe undirected dataset-pair shards")
        self._datasets = datasets
        self._distance_cutoff = distance_cutoff
        self._distance_sharpness = distance_sharpness
        self._temporal_window = temporal_window
        self._shard_specs = self._manifest["shards"]
        self._connections: OrderedDict[int, sqlite3.Connection] = OrderedDict()
        self._max_open_shards = 8

        # 新逻辑：manifest 中的 dataset_index 仍是 MultiDataConfigFactory.datasets 索引。
        # 旧逻辑（单 target）的 pair_source_dataset_indices/target_dataset_index 不再使用。
        config_by_repo = {_canonical(dc.repo_id): index for index, dc in enumerate(data_configs)}
        self._dataset_metadata: dict[int, dict] = {}
        for dataset_metadata in self._manifest["datasets"]:
            repo = _canonical(dataset_metadata["repo_id"])
            if repo not in config_by_repo:
                raise ValueError(f"DTW dataset is absent from config: {dataset_metadata['repo_id']}")
            config_index = config_by_repo[repo]
            if config_index != dataset_metadata["dataset_index"]:
                raise ValueError(
                    "DTW dataset index mismatch: "
                    f"manifest={dataset_metadata['dataset_index']}, config={config_index}, repo={repo}"
                )
            self._dataset_metadata[config_index] = dataset_metadata

        # 标签与离线 DTW 使用完全相同的当前帧 SE(3)+绝对夹爪定义，并放进共享内存。
        state_keys = self._manifest["state_keys"]
        self._labels = {}
        for dataset_index in self._dataset_metadata:
            data_config = data_configs[dataset_index]
            raw_dataset = lerobot_dataset.LeRobotDataset(data_config.repo_id)
            labels = _build_state_labels(raw_dataset, state_keys)
            self._labels[dataset_index] = {
                name: torch.from_numpy(values).share_memory_() for name, values in labels.items()
            }

        # 只把轻量的 episode-pair 索引放入内存；双向时间映射在 __getitem__ 中从 SQLite 分片随机读取。
        self._candidates_by_episode: dict[tuple[int, int], list[tuple[int, int, bool, float]]] = {}
        for shard_index, shard_spec in enumerate(self._shard_specs):
            shard_path = self._pair_info_dir / shard_spec["path"]
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing DTW shard: {shard_path}")
            with sqlite3.connect(f"file:{shard_path}?mode=ro", uri=True) as connection:
                metadata = connection.execute(
                    "SELECT schema_version, left_dataset_index, right_dataset_index FROM metadata"
                ).fetchone()
                expected = (
                    3,
                    shard_spec["left_dataset_index"],
                    shard_spec["right_dataset_index"],
                )
                if metadata != expected:
                    raise ValueError(f"DTW shard metadata mismatch for {shard_path}: {metadata} != {expected}")
                rows = connection.execute(
                    "SELECT pair_index, left_episode_list_index, right_episode_list_index, normalized_distance "
                    "FROM pairs"
                )
                for pair_index, left_episode, right_episode, distance in rows:
                    left_key = (shard_spec["left_dataset_index"], left_episode)
                    right_key = (shard_spec["right_dataset_index"], right_episode)
                    self._candidates_by_episode.setdefault(left_key, []).append(
                        (shard_index, pair_index, True, distance)
                    )
                    self._candidates_by_episode.setdefault(right_key, []).append(
                        (shard_index, pair_index, False, distance)
                    )

        # 没有新增两级均匀采样：直接展平所有参与数据集的帧，数据量自然决定锚点占比。
        self._flat_anchor_frames = []
        for dataset_index, dataset_metadata in self._dataset_metadata.items():
            for episode_index, episode in enumerate(dataset_metadata["episodes"]):
                if (dataset_index, episode_index) not in self._candidates_by_episode:
                    continue
                self._flat_anchor_frames.extend(
                    (dataset_index, episode_index, local_t) for local_t in range(len(episode["indices"]))
                )
        if not self._flat_anchor_frames:
            raise ValueError("Undirected DTW shards contain no sampleable anchor frames")

    def __len__(self) -> int:
        return len(self._flat_anchor_frames)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connections"] = OrderedDict()
        return state

    def _connection(self, shard_index: int) -> sqlite3.Connection:
        connection = self._connections.pop(shard_index, None)
        if connection is None:
            shard_path = self._pair_info_dir / self._shard_specs[shard_index]["path"]
            connection = sqlite3.connect(
                f"file:{shard_path}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
        self._connections[shard_index] = connection
        while len(self._connections) > self._max_open_shards:
            _, old_connection = self._connections.popitem(last=False)
            old_connection.close()
        return connection

    def _load_pair(self, shard_index: int, pair_index: int):
        row = (
            self._connection(shard_index)
            .execute(
                "SELECT left_episode_list_index, right_episode_list_index, left_to_right, right_to_left "
                "FROM pairs WHERE pair_index = ?",
                (pair_index,),
            )
            .fetchone()
        )
        if row is None:
            raise IndexError(f"Missing pair {pair_index} in shard {shard_index}")
        left_episode, right_episode, left_blob, right_blob = row
        return (
            left_episode,
            right_episode,
            json.loads(zlib.decompress(left_blob)),
            json.loads(zlib.decompress(right_blob)),
        )

    def __getitem__(self, index: int):
        anchor_dataset_index, anchor_episode_index, anchor_t = self._flat_anchor_frames[index]
        anchor_episode = self._dataset_metadata[anchor_dataset_index]["episodes"][anchor_episode_index]
        candidates = self._candidates_by_episode[(anchor_dataset_index, anchor_episode_index)]
        distances = torch.tensor([candidate[3] for candidate in candidates], dtype=torch.float64)
        weights = torch.sigmoid(self._distance_sharpness * (self._distance_cutoff - distances))
        if float(weights.sum()) <= 0:
            weights = torch.ones_like(weights)
        candidate = candidates[int(torch.multinomial(weights, 1).item())]
        shard_index, pair_index, anchor_is_left, _ = candidate
        shard_spec = self._shard_specs[shard_index]
        left_episode_index, right_episode_index, left_to_right, right_to_left = self._load_pair(shard_index, pair_index)
        if anchor_is_left:
            partner_dataset_index = shard_spec["right_dataset_index"]
            partner_episode_index = right_episode_index
            aligned_partner_times = left_to_right[anchor_t]
        else:
            partner_dataset_index = shard_spec["left_dataset_index"]
            partner_episode_index = left_episode_index
            aligned_partner_times = right_to_left[anchor_t]
        partner_episode = self._dataset_metadata[partner_dataset_index]["episodes"][partner_episode_index]
        partner_t = int(aligned_partner_times[int(torch.randint(len(aligned_partner_times), (1,)).item())])
        if self._temporal_window > 0:
            offset = int(torch.randint(-self._temporal_window, self._temporal_window + 1, (1,)).item())
            partner_t = min(max(partner_t + offset, 0), len(partner_episode["indices"]) - 1)

        # 为兼容现有 train_uot.py，对齐伙伴命名为 source，当前展平帧命名为 target。
        source_sample = self._datasets[partner_dataset_index][partner_episode["indices"][partner_t]]
        target_sample = self._datasets[anchor_dataset_index][anchor_episode["indices"][anchor_t]]
        return {
            "source": source_sample,
            "target": target_sample,
            "source_label": {
                name: values[partner_episode["indices"][partner_t]]
                for name, values in self._labels[partner_dataset_index].items()
            },
            "target_label": {
                name: values[anchor_episode["indices"][anchor_t]]
                for name, values in self._labels[anchor_dataset_index].items()
            },
        }


class OTDataLoader:
    """将成对字典批次转换为训练步所需的 Observation 与状态标签。"""

    def __init__(self, torch_loader: _data_loader.TorchDataLoader):
        self._torch_loader = torch_loader

    def __iter__(self):
        for batch in self._torch_loader:
            yield (
                _model.Observation.from_dict(batch["source"]),
                _model.Observation.from_dict(batch["target"]),
                batch["source_label"],
                batch["target_label"],
            )


def create_uot_loaders(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding,
) -> tuple[MultiDataLoaderImpl, OTDataLoader]:
    """一次构建共享 transforms/norm-stats 的 BC 与 UOT 两条数据流。"""
    if config.uot is None or not config.uot.enabled:
        raise ValueError("The selected config does not enable UOT")
    if not isinstance(config.data, _config.MultiDataConfigFactory):
        raise TypeError("UOT co-training requires MultiDataConfigFactory")
    if config.uot.ot_batch_size % jax.device_count() != 0:
        raise ValueError("uot.ot_batch_size must be divisible by the number of JAX devices")

    data_configs = config.data.create_all(config.assets_dirs, config.model)
    weights = config.data.weights
    data_configs_and_weights = [
        (data_config, weights[index] if weights and index < len(weights) else 1.0)
        for index, data_config in enumerate(data_configs)
    ]
    bc_loader = create_multi_data_loader(
        config,
        data_configs_and_weights,
        sharding=sharding,
        shuffle=True,
    )
    datasets = []
    for data_config in data_configs:
        dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
        datasets.append(_data_loader.transform_dataset(dataset, data_config))
    paired_dataset = DTWPairedDataset(
        datasets,
        data_configs,
        config.uot.pair_info_dir,
        distance_cutoff=config.uot.dtw_distance_cutoff,
        distance_sharpness=config.uot.dtw_distance_sharpness,
        temporal_window=config.uot.temporal_window,
    )
    torch_loader = _data_loader.TorchDataLoader(
        paired_dataset,
        local_batch_size=config.uot.ot_batch_size // jax.process_count(),
        sharding=sharding,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed + 1,
    )
    return bc_loader, OTDataLoader(torch_loader)
