"""离线生成跨数据集或数据集内的无向 DTW 轨迹配对。

每只手可使用当前帧的 EEF position、rotation 和 gripper。Rotation6D 与
wxyz quaternion 都先转换为旋转矩阵。DTW 对选中的状态块计算等权、按块维度归一
的平方 L2 距离。
"""

# ruff: noqa: RUF001, RUF002, RUF003

from __future__ import annotations

import argparse
from collections.abc import Iterator
import dataclasses
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any
import zlib

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
from numba import njit
import numpy as np

from openpi.training.dtw_features import DEFAULT_DTW_FEATURE_BLOCKS
from openpi.training.dtw_features import DTWFeatureBlock
from openpi.training.dtw_features import extract_episodes as _extract_dataset_episodes
from openpi.training.dtw_features import legacy_arm_features
from openpi.training.dtw_features import validate_dtw_feature_blocks


def _extract_episodes(
    repo_id: str,
    arm_features: list[dict[str, Any]],
    feature_blocks: tuple[DTWFeatureBlock, ...],
) -> list[dict[str, Any]]:
    dataset = lerobot_dataset.LeRobotDataset(repo_id)
    episodes = _extract_dataset_episodes(dataset, arm_features, feature_blocks)
    for episode in episodes:
        episode["dtw_state"] = {name: values.tolist() for name, values in episode["dtw_state"].items()}
    return episodes


@njit(cache=False)
def _dtw_core(
    source_blocks: tuple[np.ndarray, ...],
    target_blocks: tuple[np.ndarray, ...],
):
    """DTW with equally weighted dimension-normalized squared-L2 state blocks."""
    ns, nt = len(source_blocks[0]), len(target_blocks[0])
    block_count = len(source_blocks)
    accumulated = np.full((ns + 1, nt + 1), np.inf, dtype=np.float64)
    accumulated[0, 0] = 0.0
    predecessor = np.zeros((ns + 1, nt + 1), dtype=np.int8)
    for source_t in range(1, ns + 1):
        for target_t in range(1, nt + 1):
            block_distance_sum = np.float32(0.0)
            for block_index in range(block_count):
                source_block = source_blocks[block_index]
                target_block = target_blocks[block_index]
                block_distance_sum += np.mean((source_block[source_t - 1] - target_block[target_t - 1]) ** 2)
            squared_distance = block_distance_sum / float(block_count)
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
    left_blocks = tuple(left.values())
    right_blocks = tuple(right[name] for name in left)
    distance, path_left, path_right = _dtw_core(left_blocks, right_blocks)
    left_length = len(left_blocks[0])
    right_length = len(right_blocks[0])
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
    length = len(next(iter(state.values())))
    sample_times = np.linspace(0, length - 1, points)
    left = np.floor(sample_times).astype(int)
    right = np.minimum(left + 1, length - 1)
    ratio = (sample_times - left)[:, None]
    descriptor_parts = []
    for values in state.values():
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
    pairing_scope = pairing_config.pairing_scope
    if pairing_scope == "cross_dataset" and len(dataset_indices) < 2:
        raise ValueError(f"Config {config_name!r} needs at least two datasets for cross-dataset DTW pairing")
    if not dataset_indices:
        raise ValueError(f"Config {config_name!r} selects no datasets for DTW pairing")

    configured_features = pairing_config.dtw_arm_features
    arm_features = (
        [dataclasses.asdict(feature) for feature in configured_features]
        if configured_features is not None
        else legacy_arm_features(
            pairing_config.dtw_xyz_keys,
            pairing_config.dtw_rotation_keys,
            pairing_config.dtw_gripper_keys,
        )
    )

    return {
        "datasets": [(index, datasets[index].repo_id) for index in dataset_indices],
        "output_dir": pairing_config.pair_info_dir,
        "pairing_mode": getattr(pairing_config, "pairing_mode", "episode"),
        "pairing_scope": pairing_scope,
        "arm_features": arm_features,
        "feature_blocks": pairing_config.dtw_feature_blocks,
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
    same_dataset = left["dataset_index"] == right["dataset_index"]
    left_states = [_episode_state(episode) for episode in left["episodes"]]
    left_descriptors = [_trajectory_descriptor(state) for state in left_states]
    emitted_within_pairs: set[tuple[int, int]] = set()
    for right_episode_index, right_episode in enumerate(right["episodes"]):
        right_state = _episode_state(right_episode)
        right_descriptor = _trajectory_descriptor(right_state)
        if same_dataset and top_k <= 0 and candidate_pool <= 0:
            # Full within-dataset pairing: compute the undirected upper triangle exactly once.
            left_episode_indices = list(range(right_episode_index))
        else:
            left_episode_indices = [
                index for index in range(len(left_states)) if not same_dataset or index != right_episode_index
            ]
        if candidate_pool > 0 and len(left_episode_indices) > candidate_pool:
            descriptor_distances = [
                (np.linalg.norm(left_descriptors[index] - right_descriptor), index)
                for index in left_episode_indices
            ]
            descriptor_distances.sort(key=lambda item: item[0])
            left_episode_indices = [index for _, index in descriptor_distances[:candidate_pool]]

        candidates = []
        for left_episode_index in left_episode_indices:
            left_state = left_states[left_episode_index]
            distance, left_to_right, right_to_left = _dtw(left_state, right_state)
            candidates.append(
                {
                    "left_episode_list_index": left_episode_index,
                    "right_episode_list_index": right_episode_index,
                    "normalized_distance": distance
                    / max(len(left["episodes"][left_episode_index]["indices"]), len(right_episode["indices"])),
                    "left_to_right": left_to_right,
                    "right_to_left": right_to_left,
                }
            )
        candidates.sort(key=lambda item: item["normalized_distance"])
        retained = candidates[:top_k] if top_k > 0 else candidates
        for candidate in retained:
            output_candidate = candidate
            if same_dataset:
                left_index = candidate["left_episode_list_index"]
                right_index = candidate["right_episode_list_index"]
                pair_key = tuple(sorted((left_index, right_index)))
                if pair_key in emitted_within_pairs:
                    continue
                emitted_within_pairs.add(pair_key)
                if left_index > right_index:
                    output_candidate = {
                        **candidate,
                        "left_episode_list_index": right_index,
                        "right_episode_list_index": left_index,
                        "left_to_right": candidate["right_to_left"],
                        "right_to_left": candidate["left_to_right"],
                    }
            yield output_candidate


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


def _parse_pair_filters(
    values: list[str] | None,
    *,
    pairing_scope: str,
) -> set[tuple[int, int]] | None:
    if not values:
        return None
    result = set()
    for value in values:
        try:
            first, second = (int(part) for part in value.split(":", maxsplit=1))
        except ValueError as error:
            raise ValueError(f"Invalid --pair {value!r}; expected CONFIG_INDEX:CONFIG_INDEX") from error
        if first == second and pairing_scope == "cross_dataset":
            raise ValueError(f"Invalid --pair {value!r}; within-dataset pairs require within_dataset or both scope")
        if first != second and pairing_scope == "within_dataset":
            raise ValueError(f"Invalid --pair {value!r}; cross-dataset pairs require cross_dataset or both scope")
        result.add(tuple(sorted((first, second))))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute undirected DTW shards for UOT/PSA co-training")
    parser.add_argument("--config-name", help="从已注册训练配置读取无向配对参数")
    parser.add_argument("--dataset", action="append", help="手动指定参与配对的数据集路径；可重复传入")
    parser.add_argument("--output-dir", help="输出 manifest.json 和无向分片的目录")
    parser.add_argument("--pair", action="append", help="仅生成指定配置索引对，格式 LEFT:RIGHT；可重复")
    parser.add_argument(
        "--pairing-scope",
        choices=("cross_dataset", "within_dataset", "both"),
        help="生成跨数据集、数据集内或两者的 episode 配对",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的分片")
    # 旧逻辑（单 target）使用 --source/--target/--output，不删除历史说明，但新脚本不再接受这三个参数。
    # parser.add_argument("--source", action="append")
    # parser.add_argument("--target")
    # parser.add_argument("--output")
    parser.add_argument("--xyz-key", action="append", dest="xyz_keys", help="绝对 XYZ 列；每只手一次")
    parser.add_argument("--rotation-key", action="append", dest="rotation_keys", help="绝对 rot6d 列；每只手一次")
    parser.add_argument("--gripper-key", action="append", dest="gripper_keys", help="绝对夹爪状态列；每只手一次")
    parser.add_argument("--top-k", type=int, help="每条 right 轨迹仅保留最近 K 条 left 轨迹；0 表示全部")
    parser.add_argument(
        "--candidate-pool",
        type=int,
        help="每条 right 轨迹先按描述子筛选 K 条 left 轨迹再做精确 DTW；0 表示全量",
    )
    args = parser.parse_args()
    config_parameters = _pairing_parameters_from_config(args.config_name) if args.config_name else {}
    if config_parameters.get("pairing_mode") == "action_chunk":
        parser.error("Use python -m scripts.precompute_action_chunk_dtw for action_chunk pairing")
    dataset_entries = list(enumerate(args.dataset)) if args.dataset is not None else config_parameters.get("datasets")
    output_dir_arg = args.output_dir if args.output_dir is not None else config_parameters.get("output_dir")
    pairing_scope = args.pairing_scope or config_parameters.get("pairing_scope", "cross_dataset")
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
    cli_uses_legacy_keys = any(value is not None for value in (args.xyz_keys, args.rotation_keys, args.gripper_keys))
    arm_features = (
        legacy_arm_features(xyz_keys, rotation_keys, gripper_keys)
        if cli_uses_legacy_keys or "arm_features" not in config_parameters
        else config_parameters["arm_features"]
    )
    try:
        feature_blocks = validate_dtw_feature_blocks(
            config_parameters.get("feature_blocks", DEFAULT_DTW_FEATURE_BLOCKS)
        )
    except ValueError as error:
        parser.error(str(error))
    top_k = args.top_k if args.top_k is not None else config_parameters.get("top_k", 0)
    candidate_pool = (
        args.candidate_pool if args.candidate_pool is not None else config_parameters.get("candidate_pool", 0)
    )
    if not dataset_entries:
        parser.error("At least one --dataset value is required, or use --config-name")
    if pairing_scope == "cross_dataset" and len(dataset_entries) < 2:
        parser.error("cross_dataset pairing requires at least two datasets")
    if not output_dir_arg:
        parser.error("--output-dir is required, or configure uot.pair_info_dir")

    dataset_entries = sorted(dataset_entries)
    dataset_indices = [index for index, _ in dataset_entries]
    if len(set(dataset_indices)) != len(dataset_indices):
        raise ValueError("Dataset config indices must be unique")
    pair_filters = _parse_pair_filters(args.pair, pairing_scope=pairing_scope)
    selected_index_set = set(dataset_indices)
    if pair_filters is not None:
        invalid_pairs = [pair for pair in pair_filters if not set(pair) <= selected_index_set]
        if invalid_pairs:
            raise ValueError(f"--pair values reference datasets outside the selected set: {invalid_pairs}")

    output_dir = Path(output_dir_arg)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as file:
            existing_manifest = json.load(file)
        if existing_manifest.get("pairing") == "action_chunk_distances":
            parser.error(f"{output_dir} contains an action-chunk DTW artifact; use a different --output-dir")
        existing_blocks = tuple(existing_manifest.get("dtw_feature_blocks", DEFAULT_DTW_FEATURE_BLOCKS))
        if existing_blocks != feature_blocks:
            parser.error(
                f"{output_dir} contains DTW pairs configured for {existing_blocks}. "
                f"Use a different --output-dir (or pair_info_dir) for {feature_blocks}."
            )

    datasets = []
    for dataset_index, repo_id in dataset_entries:
        print(f"Loading dataset {dataset_index}: {repo_id}")
        datasets.append(
            {
                "dataset_index": dataset_index,
                "repo_id": repo_id,
                "episodes": _extract_episodes(repo_id, arm_features, feature_blocks),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    # manifest 始终描述完整的无向配对图; --pair 只限制本次实际计算的分片。
    # 这样可以安全地分批或并行生成分片, 不会把此前生成的分片从训练入口隐藏掉。
    shard_specs = []

    def append_shard(left: dict[str, Any], right: dict[str, Any]) -> None:
        pair_key = (left["dataset_index"], right["dataset_index"])
        stem = f"pair_{pair_key[0]:03d}_{pair_key[1]:03d}"
        shard_specs.append(
            {
                "left_dataset_index": pair_key[0],
                "right_dataset_index": pair_key[1],
                "path": f"{stem}.sqlite3",
            }
        )

    if pairing_scope in ("cross_dataset", "both"):
        for left_position, left in enumerate(datasets):
            for right in datasets[left_position + 1 :]:
                append_shard(left, right)
    if pairing_scope in ("within_dataset", "both"):
        for dataset in datasets:
            append_shard(dataset, dataset)

    manifest = {
        "schema_version": 3,
        "pairing": "undirected_dataset_pairs",
        "pairing_scope": pairing_scope,
        "dtw_arm_features": arm_features,
        "dtw_feature_blocks": feature_blocks,
        "state_keys": {
            "translation": [arm["position"]["key"] for arm in arm_features],
            "rotation": [arm["rotation"]["key"] for arm in arm_features],
            "gripper": [arm["gripper"]["key"] for arm in arm_features],
        },
        "state_definition": "current_frame_absolute_se3_absolute_gripper",
        "state_block_dims": {
            block: {"translation": 3, "rotation": 9, "gripper": 1}[block] * len(arm_features)
            for block in feature_blocks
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
    _write_json(manifest_path, manifest)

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
