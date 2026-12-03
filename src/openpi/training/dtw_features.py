"""Shared DTW feature extraction for offline pairing and UOT labels."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

RotationRepresentation = Literal["rotation6d", "quaternion_wxyz"]
DTWFeatureBlock = Literal["translation", "rotation", "gripper"]
DEFAULT_DTW_FEATURE_BLOCKS: tuple[DTWFeatureBlock, ...] = ("translation", "rotation", "gripper")


def validate_dtw_feature_blocks(blocks: tuple[DTWFeatureBlock, ...]) -> tuple[DTWFeatureBlock, ...]:
    """Validate the selected blocks and use a consistent order for distance calculations."""
    if not blocks or len(set(blocks)) != len(blocks) or not set(blocks).issubset(DEFAULT_DTW_FEATURE_BLOCKS):
        raise ValueError(f"DTW feature blocks must be a non-empty subset of {DEFAULT_DTW_FEATURE_BLOCKS}: {blocks}")
    return tuple(block for block in DEFAULT_DTW_FEATURE_BLOCKS if block in blocks)


def legacy_arm_features(
    xyz_keys: list[str] | tuple[str, ...],
    rotation_keys: list[str] | tuple[str, ...],
    gripper_keys: list[str] | tuple[str, ...],
) -> list[dict[str, Any]]:
    """Convert the legacy three-key-list configuration to structured arm specs."""
    if not (len(xyz_keys) == len(rotation_keys) == len(gripper_keys)):
        raise ValueError("Pass exactly one position, rotation and gripper key per arm")
    return [
        {
            "position": {"key": position_key, "start": None, "stop": None},
            "rotation": {
                "key": rotation_key,
                "representation": "rotation6d",
                "start": None,
                "stop": None,
            },
            "gripper": {"key": gripper_key, "start": None, "stop": None},
        }
        for position_key, rotation_key, gripper_key in zip(
            xyz_keys, rotation_keys, gripper_keys, strict=True
        )
    ]


def arm_features_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Read structured specs, with schema-v3 legacy manifests as a fallback."""
    if features := manifest.get("dtw_arm_features"):
        return features
    state_keys = manifest["state_keys"]
    return legacy_arm_features(
        state_keys["translation"],
        state_keys["rotation"],
        state_keys["gripper"],
    )


def _column(dataset, key: str) -> np.ndarray:
    if not hasattr(dataset, "hf_dataset"):
        raise AttributeError("LeRobotDataset has no hf_dataset attribute")
    return np.asarray(dataset.hf_dataset[key])


def _current_frame(column: np.ndarray, *, key: str) -> np.ndarray:
    """Return the current frame from an optional observation history."""
    column = np.asarray(column, dtype=np.float32)
    if column.ndim >= 3:
        column = column[:, -1]
    return column.reshape(len(column), -1)


def _field(column: np.ndarray, spec: dict[str, Any], *, expected_dim: int, name: str) -> np.ndarray:
    start, stop = spec.get("start"), spec.get("stop")
    if start is not None or stop is not None:
        column = column[:, slice(start, stop)]
    if column.shape[-1] != expected_dim:
        raise ValueError(
            f"{name} field {spec['key']!r} must select {expected_dim} values, got {column.shape}"
        )
    return column


def _normalize(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(norms < eps):
        bad_index = int(np.flatnonzero(norms.reshape(-1) < eps)[0])
        raise ValueError(f"Rotation representation has near-zero norm at flattened row {bad_index}")
    return vector / norms


def _rot6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    first = _normalize(rotation_6d[..., :3])
    second = rotation_6d[..., 3:]
    second = _normalize(second - np.sum(first * second, axis=-1, keepdims=True) * first)
    third = np.cross(first, second, axis=-1)
    return np.stack((first, second, third), axis=-2)


def _quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _normalize(quaternion)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def _rotation_to_matrix(rotation: np.ndarray, representation: RotationRepresentation) -> np.ndarray:
    if representation == "rotation6d":
        return _rot6d_to_matrix(rotation)
    if representation == "quaternion_wxyz":
        return _quaternion_wxyz_to_matrix(rotation)
    raise ValueError(f"Unsupported DTW rotation representation: {representation!r}")


def extract_episodes(
    dataset,
    arm_features: list[dict[str, Any]],
    feature_blocks: tuple[DTWFeatureBlock, ...] = DEFAULT_DTW_FEATURE_BLOCKS,
) -> list[dict[str, Any]]:
    """Extract the selected absolute EEF state blocks for every episode."""
    feature_blocks = validate_dtw_feature_blocks(feature_blocks)
    if not arm_features:
        raise ValueError("At least one DTW arm feature must be configured")
    episode_indices = _column(dataset, "episode_index").reshape(-1)
    frame_indices = _column(dataset, "frame_index").reshape(-1)
    column_cache: dict[str, np.ndarray] = {}

    def current(key: str) -> np.ndarray:
        if key not in column_cache:
            column_cache[key] = _current_frame(_column(dataset, key), key=key)
        return column_cache[key]

    block_columns: dict[str, list[np.ndarray]] = {block: [] for block in feature_blocks}
    for arm_index, arm in enumerate(arm_features):
        for block in feature_blocks:
            spec = arm["position" if block == "translation" else block]
            expected_dim = 3 if block == "translation" else 1
            if block == "rotation":
                representation = spec["representation"]
                expected_dim = 6 if representation == "rotation6d" else 4
            values = _field(current(spec["key"]), spec, expected_dim=expected_dim, name=f"arm {arm_index} {block}")
            if block == "rotation":
                values = _rotation_to_matrix(values, representation).reshape(len(values), 9)
            block_columns[block].append(values)

    episodes = []
    for episode_id in np.unique(episode_indices):
        indices = np.flatnonzero(episode_indices == episode_id)
        indices = indices[np.argsort(frame_indices[indices])]
        state = {
            name: np.concatenate([values[indices] for values in columns], axis=-1)
            for name, columns in block_columns.items()
        }
        episodes.append(
            {
                "episode_index": int(episode_id),
                "indices": indices.astype(int).tolist(),
                "dtw_state": {name: values.astype(np.float32) for name, values in state.items()},
            }
        )
    return episodes


def build_state_labels(dataset, arm_features: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Place shared absolute-pose DTW features back at their global frame indices."""
    episodes = extract_episodes(dataset, arm_features)
    if not episodes:
        raise ValueError("DTW dataset contains no episodes")
    frame_count = len(dataset.hf_dataset)
    first_state = episodes[0]["dtw_state"]
    labels = {
        name: np.empty((frame_count, values.shape[-1]), dtype=np.float32)
        for name, values in first_state.items()
    }
    for episode in episodes:
        indices = np.asarray(episode["indices"], dtype=np.int64)
        for name, values in episode["dtw_state"].items():
            labels[name][indices] = values
    return labels
