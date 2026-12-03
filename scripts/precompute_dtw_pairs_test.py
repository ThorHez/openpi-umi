# ruff: noqa: SLF001

from __future__ import annotations

import numpy as np

from scripts import precompute_dtw_pairs


def _episode(value: float):
    state = {
        "translation": [[value, 0.0, 0.0]],
        "rotation": [np.eye(3, dtype=np.float32).reshape(-1).tolist()],
        "gripper": [[0.0]],
    }
    return {"episode_index": int(value), "indices": [int(value)], "dtw_state": state}


def test_within_dataset_pairs_exclude_self_and_are_undirected(monkeypatch):
    dataset = {"dataset_index": 0, "episodes": [_episode(0), _episode(1), _episode(2)]}

    def fake_dtw(left, right):
        distance = abs(float(left["translation"][0, 0] - right["translation"][0, 0]))
        return distance, [[0]], [[0]]

    monkeypatch.setattr(precompute_dtw_pairs, "_dtw", fake_dtw)
    pairs = list(precompute_dtw_pairs._iter_dataset_pair(dataset, dataset, top_k=0, candidate_pool=0))

    episode_pairs = {
        (pair["left_episode_list_index"], pair["right_episode_list_index"]) for pair in pairs
    }
    assert episode_pairs == {(0, 1), (0, 2), (1, 2)}
    assert all(left != right for left, right in episode_pairs)


def test_pair_filter_allows_same_dataset_only_for_compatible_scope():
    assert precompute_dtw_pairs._parse_pair_filters(["0:0"], pairing_scope="within_dataset") == {(0, 0)}
    assert precompute_dtw_pairs._parse_pair_filters(["0:0"], pairing_scope="both") == {(0, 0)}


def test_xyz_only_changes_candidate_selection_and_dtw_distance():
    def episode(index: int, x: float, gripper: float):
        return {
            "episode_index": index,
            "indices": [index],
            "dtw_state": {"translation": [[x, 0.0, 0.0]], "gripper": [[gripper]]},
        }

    left = {"dataset_index": 0, "episodes": [episode(0, 1.0, 10.0), episode(1, 2.0, 0.0)]}
    right = {"dataset_index": 1, "episodes": [episode(0, 0.0, 0.0)]}

    with_gripper = next(precompute_dtw_pairs._iter_dataset_pair(left, right, top_k=1, candidate_pool=1))
    assert with_gripper["left_episode_list_index"] == 1
    np.testing.assert_allclose(with_gripper["normalized_distance"], 2.0 / 3.0)

    for item in left["episodes"] + right["episodes"]:
        del item["dtw_state"]["gripper"]
    xyz = next(precompute_dtw_pairs._iter_dataset_pair(left, right, top_k=1, candidate_pool=1))
    assert xyz["left_episode_list_index"] == 0
    np.testing.assert_allclose(xyz["normalized_distance"], 1.0 / 3.0)
    assert xyz["left_to_right"] == xyz["right_to_left"] == [[0]]
