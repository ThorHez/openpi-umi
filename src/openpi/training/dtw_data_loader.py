"""Read paired observations and action chunks from undirected episode DTW shards."""

# ruff: noqa: RUF002, RUF003

from __future__ import annotations

from collections import OrderedDict
import gzip
import json
from pathlib import Path
import sqlite3
import zlib

import torch

import openpi.training.config as _config


def _canonical(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _read_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


class DTWPairedDataset(torch.utils.data.Dataset):
    """从无向 DTW 分片读取成对帧，保持旧训练接口的 source/target 返回形式。"""

    def __init__(
        self,
        datasets: list[torch.utils.data.Dataset],
        data_configs: list[_config.DataConfig],
        pair_info_dir: str,
        *,
        distance_cutoff: float,
        distance_sharpness: float | None,
        temporal_window: int,
    ):
        self._pair_info_dir = Path(pair_info_dir)
        self._manifest = _read_json(self._pair_info_dir / "manifest.json")
        if self._manifest.get("schema_version") != 3:
            raise ValueError("Unsupported DTW manifest schema; regenerate it with precompute_dtw_pairs.py")
        if self._manifest.get("pairing") != "undirected_dataset_pairs":
            raise ValueError("DTW manifest does not describe undirected dataset-pair shards")
        if self._manifest.get("state_definition") != "current_frame_absolute_se3_absolute_gripper":
            raise ValueError("DTW manifest uses the legacy episode-rebased state; regenerate absolute-pose pairs")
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
                    if self._distance_sharpness is None and distance > self._distance_cutoff:
                        continue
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
        if self._distance_sharpness is None:
            candidate_index = int(torch.randint(len(candidates), (1,)).item())
        else:
            distances = torch.tensor([candidate[3] for candidate in candidates], dtype=torch.float64)
            weights = torch.sigmoid(self._distance_sharpness * (self._distance_cutoff - distances))
            if float(weights.sum()) <= 0:
                weights = torch.ones_like(weights)
            candidate_index = int(torch.multinomial(weights, 1).item())
        candidate = candidates[candidate_index]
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

        # 对齐伙伴命名为 source，当前锚点帧命名为 target。
        source_sample = self._datasets[partner_dataset_index][partner_episode["indices"][partner_t]]
        target_sample = self._datasets[anchor_dataset_index][anchor_episode["indices"][anchor_t]]
        return {"source": source_sample, "target": target_sample}
