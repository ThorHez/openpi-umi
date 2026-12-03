import json
import pickle
from types import SimpleNamespace

import numpy as np
import torch

from openpi.training.action_chunk_dtw import PAIRING
from openpi.training.action_chunk_dtw import SCHEMA_VERSION
from openpi.training.action_chunk_dtw import ActionChunkPairedDataset
from scripts.precompute_action_chunk_dtw import compute_distances


def test_chunk_dtw_scope_and_sampling(tmp_path, monkeypatch):
    # Two overlapping windows from one episode, one from another episode,
    # and one with the same episode ID in an independent dataset.
    starts = np.array([[0, 1, 3], [0, 1, 4], [0, 2, 8], [1, 1, 2]])
    windows = np.broadcast_to(np.array([0, 0, 1, 2], dtype=np.float32)[:, None, None], (4, 2, 1)).copy()
    distances = np.empty((4, 4), dtype=np.float32)
    compute_distances(windows, starts, allow_within=True, allow_cross=True, distances=distances)
    np.testing.assert_array_equal(
        distances, [[np.inf, np.inf, 1, 4], [np.inf, np.inf, 1, 4], [1, 1, np.inf, 1], [4, 4, 1, np.inf]]
    )
    compute_distances(windows, starts, allow_within=True, allow_cross=False, distances=distances)
    assert np.isinf(distances[3]).all()
    np.save(tmp_path / "starts.npy", starts)
    np.save(tmp_path / "distances.npy", distances)
    repos = [str(tmp_path / "dataset_0"), str(tmp_path / "dataset_1")]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "pairing": PAIRING,
        "horizon": 2,
        "pairing_scope": "within_dataset",
        "feature_blocks": ["translation"],
        "arm_features": [],
        "window_count": len(starts),
        "datasets": [{"dataset_index": i, "repo_id": repo, "length": 12} for i, repo in enumerate(repos)],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pairs = ActionChunkPairedDataset(
        [list(range(12)), list(range(12, 24))],
        [SimpleNamespace(repo_id=repo) for repo in repos],
        str(tmp_path),
        horizon=2,
        quantile=0.05,
        pairing_scope="within_dataset",
        feature_blocks=("translation",),
        arm_features=[],
        dataset_indices=None,
    )
    assert len(pairs) == 3
    assert pairs[0] == {"source": 8, "target": 3}
    # Worker serialization reopens the distance mmap and can choose either tied candidate.
    restored = pickle.loads(pickle.dumps(pairs))
    monkeypatch.setattr(torch, "randint", lambda high, size: torch.tensor(high - 1))
    assert restored[2] == {"source": 4, "target": 8}
