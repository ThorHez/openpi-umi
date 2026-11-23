"""为论文 Ours/UOT 离线生成跨场景 DTW 轨迹配对。

每只手使用当前帧的相对起始 SE(3) 位姿和绝对夹爪状态。即使数据列已经标记为
``wrt_start``，这里仍会以当前 episode 的第一帧再次执行 ``T_0^-1 T_t``，从而保证
不同数据集的相对位姿定义一致。DTW 的 translation、rotation 和 gripper 三块采用
等权的、按块维度归一的平方 L2 距离。
"""

# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import argparse
from collections.abc import Iterator
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any
import zlib

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
from numba import njit
import numpy as np


def _as_numpy_column(dataset, key: str) -> np.ndarray:
    """优先从 Hugging Face 表直接取列，避免为 DTW 解码所有视频。"""
    if not hasattr(dataset, "hf_dataset"):
        raise AttributeError("LeRobotDataset has no hf_dataset attribute")
    return np.asarray(dataset.hf_dataset[key])


def _current_frame(column: np.ndarray, *, expected_dim: int, key: str) -> np.ndarray:
    """Return only the current (last) state from an optional observation history."""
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
    """Convert the repository's two-row 6D rotation representation to SO(3)."""
    first = _normalize(rotation_6d[..., :3])
    second = rotation_6d[..., 3:]
    second = _normalize(second - np.sum(first * second, axis=-1, keepdims=True) * first)
    third = np.cross(first, second, axis=-1)
    return np.stack((first, second, third), axis=-2)


def _episode_relative_state(
    positions: list[np.ndarray],
    rotations: list[np.ndarray],
    grippers: list[np.ndarray],
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build current-frame state and strictly rebase every arm to episode frame zero."""
    translation_parts = []
    rotation_parts = []
    gripper_parts = []
    for position, rotation, gripper in zip(positions, rotations, grippers, strict=True):
        episode_position = position[indices]
        episode_rotation = _rot6d_to_matrix(rotation[indices])
        initial_rotation_inverse = episode_rotation[0].T
        relative_rotation = np.einsum("ij,tjk->tik", initial_rotation_inverse, episode_rotation)
        relative_translation = np.einsum("ij,tj->ti", initial_rotation_inverse, episode_position - episode_position[0])
        translation_parts.append(relative_translation)
        rotation_parts.append(relative_rotation.reshape(len(indices), 9))
        gripper_parts.append(gripper[indices])
    return {
        "translation": np.concatenate(translation_parts, axis=-1).astype(np.float32),
        "rotation": np.concatenate(rotation_parts, axis=-1).astype(np.float32),
        "gripper": np.concatenate(gripper_parts, axis=-1).astype(np.float32),
    }


def _extract_episodes(
    repo_id: str,
    xyz_keys: list[str],
    rotation_keys: list[str],
    gripper_keys: list[str],
) -> list[dict[str, Any]]:
    dataset = lerobot_dataset.LeRobotDataset(repo_id)
    episode_indices = _as_numpy_column(dataset, "episode_index").reshape(-1)
    frame_indices = _as_numpy_column(dataset, "frame_index").reshape(-1)
    position_columns = [_current_frame(_as_numpy_column(dataset, key), expected_dim=3, key=key) for key in xyz_keys]
    rotation_columns = [
        _current_frame(_as_numpy_column(dataset, key), expected_dim=6, key=key) for key in rotation_keys
    ]
    gripper_columns = [_current_frame(_as_numpy_column(dataset, key), expected_dim=1, key=key) for key in gripper_keys]

    episodes = []
    for episode_id in np.unique(episode_indices):
        global_indices = np.flatnonzero(episode_indices == episode_id)
        order = np.argsort(frame_indices[global_indices])
        global_indices = global_indices[order]
        state = _episode_relative_state(position_columns, rotation_columns, gripper_columns, global_indices)
        episodes.append(
            {
                "episode_index": int(episode_id),
                "indices": global_indices.astype(int).tolist(),
                "dtw_state": {name: values.tolist() for name, values in state.items()},
            }
        )
    return episodes


@njit(cache=False)
def _dtw_core(
    source_translation: np.ndarray,
    source_rotation: np.ndarray,
    source_gripper: np.ndarray,
    target_translation: np.ndarray,
    target_rotation: np.ndarray,
    target_gripper: np.ndarray,
):
    """DTW with equally weighted dimension-normalized squared-L2 state blocks."""
    ns, nt = len(source_translation), len(target_translation)
    accumulated = np.full((ns + 1, nt + 1), np.inf, dtype=np.float64)
    accumulated[0, 0] = 0.0
    predecessor = np.zeros((ns + 1, nt + 1), dtype=np.int8)
    for source_t in range(1, ns + 1):
        for target_t in range(1, nt + 1):
            translation_distance = np.mean((source_translation[source_t - 1] - target_translation[target_t - 1]) ** 2)
            rotation_distance = np.mean((source_rotation[source_t - 1] - target_rotation[target_t - 1]) ** 2)
            gripper_distance = np.mean((source_gripper[source_t - 1] - target_gripper[target_t - 1]) ** 2)
            squared_distance = (translation_distance + rotation_distance + gripper_distance) / 3.0
            diagonal = accumulated[source_t - 1, target_t - 1]
            vertical = accumulated[source_t - 1, target_t]
            horizontal = accumulated[source_t, target_t - 1]
            if diagonal <= vertical and diagonal <= horizontal:
                move, previous = 0, diagonal
            elif vertical <= horizontal:
                move, previous = 1, vertical
            else:
                move, previous = 2, horizontal
            accumulated[source_t, target_t] = squared_distance + previous
            predecessor[source_t, target_t] = move

    path_source = np.empty(ns + nt, dtype=np.int64)
    path_target = np.empty(ns + nt, dtype=np.int64)
    count = 0
    source_t, target_t = ns, nt
    while source_t > 0 and target_t > 0:
        path_source[count] = source_t - 1
        path_target[count] = target_t - 1
        count += 1
        move = predecessor[source_t, target_t]
        if move == 0:
            source_t -= 1
            target_t -= 1
        elif move == 1:
            source_t -= 1
        else:
            target_t -= 1
    return accumulated[ns, nt], path_source[:count][::-1], path_target[:count][::-1]


def _path_mapping(
    anchor_path: np.ndarray,
    partner_path: np.ndarray,
    *,
    anchor_length: int,
    partner_length: int,
) -> list[list[int]]:
    """Convert one side of a DTW path into an anchor-time -> partner-times mapping."""
    mapping: list[list[int]] = [[] for _ in range(anchor_length)]
    for anchor_t, partner_t in zip(anchor_path.tolist(), partner_path.tolist(), strict=True):
        mapping[anchor_t].append(partner_t)
    for anchor_t, aligned in enumerate(mapping):
        if not aligned:
            fallback = min(round(anchor_t * max(partner_length - 1, 0) / max(anchor_length - 1, 1)), partner_length - 1)
            aligned.append(int(fallback))
        aligned[:] = sorted(set(aligned))
    return mapping


def _dtw(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> tuple[float, list[list[int]], list[list[int]]]:
    """Return one undirected DTW result with mappings available in both directions."""
    distance, path_left, path_right = _dtw_core(
        left["translation"],
        left["rotation"],
        left["gripper"],
        right["translation"],
        right["rotation"],
        right["gripper"],
    )
    left_length = len(left["translation"])
    right_length = len(right["translation"])
    return (
        float(distance),
        _path_mapping(
            path_left,
            path_right,
            anchor_length=left_length,
            partner_length=right_length,
        ),
        _path_mapping(
            path_right,
            path_left,
            anchor_length=right_length,
            partner_length=left_length,
        ),
    )


def _trajectory_descriptor(state: dict[str, np.ndarray], points: int = 16) -> np.ndarray:
    """仅用于超大轨迹库的候选预筛；不参与最终 DTW 距离或 UOT 损失。"""
    length = len(state["translation"])
    sample_times = np.linspace(0, length - 1, points)
    left = np.floor(sample_times).astype(int)
    right = np.minimum(left + 1, length - 1)
    ratio = (sample_times - left)[:, None]
    descriptor_parts = []
    for name in ("translation", "rotation", "gripper"):
        values = state[name]
        interpolated = (1.0 - ratio) * values[left] + ratio * values[right]
        descriptor_parts.append(interpolated.reshape(-1) / np.sqrt(values.shape[-1]))
    return np.concatenate(descriptor_parts)


def _pairing_parameters_from_config(config_name: str) -> dict[str, Any]:
    """Resolve undirected shard parameters from a registered training config."""
    from openpi.training import config as training_config

    train_config = training_config.get_config(config_name)
    pairing_config = (
        train_config.psa
        if train_config.psa is not None and train_config.psa.enabled
        else train_config.uot
    )
    if pairing_config is None:
        raise ValueError(f"Config {config_name!r} has neither an enabled PSAConfig nor a UOTConfig")
    datasets = getattr(train_config.data, "datasets", None)
    if not datasets:
        raise ValueError(f"Config {config_name!r} does not define a multi-dataset data config")

    dataset_indices = pairing_config.pair_dataset_indices
    if dataset_indices is None:
        dataset_indices = tuple(range(len(datasets)))
    invalid_indices = [index for index in dataset_indices if not 0 <= index < len(datasets)]
    if invalid_indices:
        raise ValueError(f"Config {config_name!r} has invalid pair dataset indices: {invalid_indices}")
    if len(set(dataset_indices)) != len(dataset_indices):
        raise ValueError(f"Config {config_name!r} has duplicate pair dataset indices")
    if len(dataset_indices) < 2:
        raise ValueError(f"Config {config_name!r} needs at least two datasets for undirected DTW pairing")

    return {
        "datasets": [(index, datasets[index].repo_id) for index in dataset_indices],
        "output_dir": pairing_config.pair_info_dir,
        "xyz_keys": list(pairing_config.dtw_xyz_keys),
        "rotation_keys": list(pairing_config.dtw_rotation_keys),
        "gripper_keys": list(pairing_config.dtw_gripper_keys),
        "top_k": pairing_config.dtw_top_k,
        "candidate_pool": pairing_config.dtw_candidate_pool,
    }


def _write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON, using gzip when the destination ends in .gz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)
    temporary.replace(path)


def _episode_state(episode: dict[str, Any]) -> dict[str, np.ndarray]:
    return {name: np.asarray(values, dtype=np.float32) for name, values in episode["dtw_state"].items()}


def _episode_metadata(episode: dict[str, Any]) -> dict[str, Any]:
    return {"episode_index": episode["episode_index"], "indices": episode["indices"]}


def _iter_dataset_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    top_k: int,
    candidate_pool: int,
) -> Iterator[dict[str, Any]]:
    """Yield each retained episode pair once, with mappings in both directions."""
    left_states = [_episode_state(episode) for episode in left["episodes"]]
    left_descriptors = [_trajectory_descriptor(state) for state in left_states]
    for right_episode_index, right_episode in enumerate(right["episodes"]):
        right_state = _episode_state(right_episode)
        right_descriptor = _trajectory_descriptor(right_state)
        left_episode_indices = list(range(len(left_states)))
        if candidate_pool > 0 and len(left_episode_indices) > candidate_pool:
            descriptor_distances = [
                np.linalg.norm(left_descriptor - right_descriptor) for left_descriptor in left_descriptors
            ]
            left_episode_indices = np.argsort(descriptor_distances)[:candidate_pool].tolist()

        candidates = []
        for left_episode_index in left_episode_indices:
            left_state = left_states[left_episode_index]
            distance, left_to_right, right_to_left = _dtw(left_state, right_state)
            candidates.append(
                {
                    "left_episode_list_index": left_episode_index,
                    "right_episode_list_index": right_episode_index,
                    "normalized_distance": distance
                    / max(len(left_state["translation"]), len(right_state["translation"])),
                    "left_to_right": left_to_right,
                    "right_to_left": right_to_left,
                }
            )
        candidates.sort(key=lambda item: item["normalized_distance"])
        yield from (candidates[:top_k] if top_k > 0 else candidates)


def _encode_mapping(mapping: list[list[int]]) -> bytes:
    compact_json = json.dumps(mapping, separators=(",", ":")).encode("utf-8")
    return zlib.compress(compact_json, level=6)


def _write_pair_database(
    path: Path,
    pairs: Iterator[dict[str, Any]],
    *,
    left_dataset_index: int,
    right_dataset_index: int,
) -> int:
    """Write one dataset-pair shard as a random-access SQLite database."""
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            """
            CREATE TABLE metadata (
                schema_version INTEGER NOT NULL,
                left_dataset_index INTEGER NOT NULL,
                right_dataset_index INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO metadata VALUES (?, ?, ?)",
            (3, left_dataset_index, right_dataset_index),
        )
        connection.execute(
            """
            CREATE TABLE pairs (
                pair_index INTEGER PRIMARY KEY,
                left_episode_list_index INTEGER NOT NULL,
                right_episode_list_index INTEGER NOT NULL,
                normalized_distance REAL NOT NULL,
                left_to_right BLOB NOT NULL,
                right_to_left BLOB NOT NULL
            )
            """
        )
        count = 0
        for count, pair in enumerate(pairs, start=1):
            connection.execute(
                "INSERT INTO pairs VALUES (?, ?, ?, ?, ?, ?)",
                (
                    count - 1,
                    pair["left_episode_list_index"],
                    pair["right_episode_list_index"],
                    pair["normalized_distance"],
                    _encode_mapping(pair["left_to_right"]),
                    _encode_mapping(pair["right_to_left"]),
                ),
            )
            if count % 1000 == 0:
                connection.commit()
        connection.execute("CREATE INDEX pairs_left_episode ON pairs(left_episode_list_index)")
        connection.execute("CREATE INDEX pairs_right_episode ON pairs(right_episode_list_index)")
        connection.commit()
    finally:
        connection.close()
    temporary.replace(path)
    return count


def _parse_pair_filters(values: list[str] | None) -> set[tuple[int, int]] | None:
    if not values:
        return None
    result = set()
    for value in values:
        try:
            first, second = (int(part) for part in value.split(":", maxsplit=1))
        except ValueError as error:
            raise ValueError(f"Invalid --pair {value!r}; expected CONFIG_INDEX:CONFIG_INDEX") from error
        if first == second:
            raise ValueError(f"Invalid --pair {value!r}; self-pairs are not generated")
        result.add(tuple(sorted((first, second))))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute undirected cross-dataset DTW shards for UOT co-training")
    parser.add_argument("--config-name", help="从已注册训练配置读取无向配对参数")
    parser.add_argument("--dataset", action="append", help="手动指定参与配对的数据集路径；可重复传入")
    parser.add_argument("--output-dir", help="输出 manifest.json 和无向分片的目录")
    parser.add_argument("--pair", action="append", help="仅生成指定配置索引对，格式 LEFT:RIGHT；可重复")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的分片")
    # 旧逻辑（单 target）使用 --source/--target/--output，不删除历史说明，但新脚本不再接受这三个参数。
    # parser.add_argument("--source", action="append")
    # parser.add_argument("--target")
    # parser.add_argument("--output")
    parser.add_argument("--xyz-key", action="append", dest="xyz_keys", help="相对起始 XYZ 列；每只手一次")
    parser.add_argument("--rotation-key", action="append", dest="rotation_keys", help="相对起始 rot6d 列；每只手一次")
    parser.add_argument("--gripper-key", action="append", dest="gripper_keys", help="绝对夹爪状态列；每只手一次")
    parser.add_argument("--top-k", type=int, help="每条 right 轨迹仅保留最近 K 条 left 轨迹；0 表示全部")
    parser.add_argument(
        "--candidate-pool",
        type=int,
        help="每条 right 轨迹先按描述子筛选 K 条 left 轨迹再做精确 DTW；0 表示全量",
    )
    args = parser.parse_args()
    config_parameters = _pairing_parameters_from_config(args.config_name) if args.config_name else {}
    dataset_entries = list(enumerate(args.dataset)) if args.dataset is not None else config_parameters.get("datasets")
    output_dir_arg = args.output_dir if args.output_dir is not None else config_parameters.get("output_dir")
    xyz_keys = (
        args.xyz_keys if args.xyz_keys is not None else config_parameters.get("xyz_keys", ["robot0_eef_pos_wrt_start"])
    )
    rotation_keys = (
        args.rotation_keys
        if args.rotation_keys is not None
        else config_parameters.get("rotation_keys", ["robot0_eef_rot_axis_angle_wrt_start"])
    )
    gripper_keys = (
        args.gripper_keys
        if args.gripper_keys is not None
        else config_parameters.get("gripper_keys", ["robot0_gripper_width"])
    )
    top_k = args.top_k if args.top_k is not None else config_parameters.get("top_k", 0)
    candidate_pool = (
        args.candidate_pool if args.candidate_pool is not None else config_parameters.get("candidate_pool", 0)
    )
    if not dataset_entries or len(dataset_entries) < 2:
        parser.error("At least two --dataset values are required, or use --config-name")
    if not output_dir_arg:
        parser.error("--output-dir is required, or configure uot.pair_info_dir")
    if not (len(xyz_keys) == len(rotation_keys) == len(gripper_keys)):
        raise ValueError("Pass exactly one xyz, rotation and gripper key per arm")

    dataset_entries = sorted(dataset_entries)
    dataset_indices = [index for index, _ in dataset_entries]
    if len(set(dataset_indices)) != len(dataset_indices):
        raise ValueError("Dataset config indices must be unique")
    pair_filters = _parse_pair_filters(args.pair)
    selected_index_set = set(dataset_indices)
    if pair_filters is not None:
        invalid_pairs = [pair for pair in pair_filters if not set(pair) <= selected_index_set]
        if invalid_pairs:
            raise ValueError(f"--pair values reference datasets outside the selected set: {invalid_pairs}")

    datasets = []
    for dataset_index, repo_id in dataset_entries:
        print(f"Loading dataset {dataset_index}: {repo_id}")
        datasets.append(
            {
                "dataset_index": dataset_index,
                "repo_id": repo_id,
                "episodes": _extract_episodes(repo_id, xyz_keys, rotation_keys, gripper_keys),
            }
        )

    output_dir = Path(output_dir_arg)
    output_dir.mkdir(parents=True, exist_ok=True)
    # manifest 始终描述完整的无向配对图; --pair 只限制本次实际计算的分片。
    # 这样可以安全地分批或并行生成分片, 不会把此前生成的分片从训练入口隐藏掉。
    shard_specs = []
    for left_position, left in enumerate(datasets):
        for right in datasets[left_position + 1 :]:
            pair_key = (left["dataset_index"], right["dataset_index"])
            stem = f"pair_{pair_key[0]:03d}_{pair_key[1]:03d}"
            shard_specs.append(
                {
                    "left_dataset_index": pair_key[0],
                    "right_dataset_index": pair_key[1],
                    "path": f"{stem}.sqlite3",
                }
            )

    manifest = {
        "schema_version": 3,
        "pairing": "undirected_dataset_pairs",
        "state_keys": {
            "translation": xyz_keys,
            "rotation": rotation_keys,
            "gripper": gripper_keys,
        },
        "state_definition": "current_frame_episode_rebased_se3_absolute_gripper",
        "state_block_dims": {
            "translation": 3 * len(xyz_keys),
            "rotation": 9 * len(rotation_keys),
            "gripper": len(gripper_keys),
        },
        "datasets": [
            {
                "dataset_index": dataset["dataset_index"],
                "repo_id": dataset["repo_id"],
                "episodes": [_episode_metadata(episode) for episode in dataset["episodes"]],
            }
            for dataset in datasets
        ],
        "shards": shard_specs,
    }
    _write_json(output_dir / "manifest.json", manifest)

    dataset_by_index = {dataset["dataset_index"]: dataset for dataset in datasets}
    for shard_spec in shard_specs:
        pair_key = (shard_spec["left_dataset_index"], shard_spec["right_dataset_index"])
        if pair_filters is not None and pair_key not in pair_filters:
            continue
        shard_path = output_dir / shard_spec["path"]
        if shard_path.exists() and not args.overwrite:
            print(f"Skipping existing shard {shard_path.name}")
            continue
        left = dataset_by_index[shard_spec["left_dataset_index"]]
        right = dataset_by_index[shard_spec["right_dataset_index"]]
        print(f"Computing {shard_path.name}: {len(left['episodes'])} x {len(right['episodes'])} episode pairs")
        pair_count = _write_pair_database(
            shard_path,
            _iter_dataset_pair(left, right, top_k=top_k, candidate_pool=candidate_pool),
            left_dataset_index=left["dataset_index"],
            right_dataset_index=right["dataset_index"],
        )
        print(f"Wrote {pair_count} episode pairs to {shard_path}")


if __name__ == "__main__":
    main()
