from __future__ import annotations

import numpy as np

from openpi.training import dtw_features


class _Dataset:
    def __init__(self, columns):
        self.hf_dataset = columns


def _arm(rotation_representation: str, rotation_key: str, rotation_stop: int):
    return {
        "position": {"key": "pose", "start": 0, "stop": 3},
        "rotation": {
            "key": rotation_key,
            "representation": rotation_representation,
            "start": 3 if rotation_key == "pose" else 0,
            "stop": rotation_stop,
        },
        "gripper": {"key": "gripper", "start": None, "stop": None},
    }


def test_quaternion_features_keep_absolute_pose_and_ignore_quaternion_sign():
    dataset = _Dataset(
        {
            "episode_index": np.array([0, 0]),
            "frame_index": np.array([0, 1]),
            "pose": np.array(
                [
                    [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
                    [2.0, 4.0, 6.0, -1.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            ),
            "gripper": np.array([[0.25], [0.75]], dtype=np.float32),
        }
    )

    episodes = dtw_features.extract_episodes(dataset, [_arm("quaternion_wxyz", "pose", 7)])
    state = episodes[0]["dtw_state"]

    np.testing.assert_allclose(state["translation"], [[1, 2, 3], [2, 4, 6]])
    np.testing.assert_allclose(state["rotation"], np.tile(np.eye(3).reshape(1, 9), (2, 1)), atol=1e-6)
    np.testing.assert_allclose(state["gripper"], [[0.25], [0.75]])


def test_rotation6d_and_quaternion_share_rotation_matrix_representation():
    quaternion_dataset = _Dataset(
        {
            "episode_index": np.array([0]),
            "frame_index": np.array([0]),
            "pose": np.array([[1, 2, 3, 1, 0, 0, 0]], dtype=np.float32),
            "gripper": np.array([[0]], dtype=np.float32),
        }
    )
    rotation6d_dataset = _Dataset(
        {
            "episode_index": np.array([0]),
            "frame_index": np.array([0]),
            "pose": np.array([[1, 2, 3]], dtype=np.float32),
            "rotation6d": np.array([[1, 0, 0, 0, 1, 0]], dtype=np.float32),
            "gripper": np.array([[0]], dtype=np.float32),
        }
    )

    quaternion_state = dtw_features.extract_episodes(
        quaternion_dataset, [_arm("quaternion_wxyz", "pose", 7)]
    )[0]["dtw_state"]
    rotation6d_state = dtw_features.extract_episodes(
        rotation6d_dataset, [_arm("rotation6d", "rotation6d", 6)]
    )[0]["dtw_state"]

    np.testing.assert_allclose(quaternion_state["rotation"], rotation6d_state["rotation"], atol=1e-6)


def test_xyz_only_extracts_both_arms_without_loading_other_columns():
    dataset = _Dataset(
        {
            "episode_index": np.array([0, 0]),
            "frame_index": np.array([1, 0]),
            "left_pose": np.array([[4, 5, 6, 0, 0, 0, 0], [1, 2, 3, 0, 0, 0, 0]]),
            "right_xyz": np.array([[10, 11, 12], [7, 8, 9]]),
        }
    )
    arms = [
        {"position": {"key": "left_pose", "start": 0, "stop": 3}},
        {"position": {"key": "right_xyz"}},
    ]

    episode = dtw_features.extract_episodes(dataset, arms, ("translation",))[0]

    assert episode["indices"] == [1, 0]
    assert set(episode["dtw_state"]) == {"translation"}
    np.testing.assert_array_equal(episode["dtw_state"]["translation"], [[1, 2, 3, 7, 8, 9], [4, 5, 6, 10, 11, 12]])
