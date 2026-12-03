"""Distance-only action-chunk artifacts and PSA sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

SCHEMA_VERSION = 1
PAIRING = "action_chunk_distances"


def distance_cutoff(distances: np.ndarray, quantile: float) -> float:
    """Find a global quantile over finite unordered window-pair distances."""
    if not 0.0 < quantile <= 1.0:
        raise ValueError("Chunk DTW quantile must be in (0, 1]")
    upper_rows = [distances[i, i + 1 :] for i in range(len(distances) - 1)]
    valid = np.concatenate([row[np.isfinite(row)] for row in upper_rows]) if upper_rows else np.empty(0)
    if not valid.size:
        raise ValueError("Chunk DTW artifact has no eligible cross-episode window pairs")
    return float(np.quantile(valid, quantile, overwrite_input=True))


class ActionChunkPairedDataset(torch.utils.data.Dataset):
    """Uniformly sample an eligible window's partner and return both start observations."""

    def __init__(
        self,
        datasets,
        data_configs,
        pair_info_dir: str,
        *,
        horizon: int,
        quantile: float,
        pairing_scope: str,
        feature_blocks: tuple[str, ...],
        arm_features: list[dict],
        dataset_indices: tuple[int, ...] | None,
    ):
        directory = Path(pair_info_dir)
        self._datasets = datasets
        self._distance_path = directory / "distances.npy"
        with (directory / "manifest.json").open(encoding="utf-8") as file:
            manifest = json.load(file)
        if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("pairing") != PAIRING:
            raise ValueError(f"Invalid action-chunk DTW artifact at {directory}")

        expected = {
            "horizon": horizon,
            "pairing_scope": pairing_scope,
            "feature_blocks": list(feature_blocks),
            "arm_features": arm_features,
        }
        for name, value in expected.items():
            if manifest[name] != value:
                raise ValueError(f"Action-chunk DTW artifact {name} mismatch at {directory}; regenerate it")

        selected = set(range(len(datasets)) if dataset_indices is None else dataset_indices)
        entries = {entry["dataset_index"]: entry for entry in manifest["datasets"]}
        if entries.keys() != selected or not selected <= set(range(len(datasets))):
            raise ValueError(f"Action-chunk DTW artifact dataset selection mismatch at {directory}")
        for index, entry in entries.items():
            if (
                data_configs[index].repo_id is None
                or Path(data_configs[index].repo_id).resolve() != Path(entry["repo_id"]).resolve()
                or len(datasets[index]) != entry["length"]
            ):
                raise ValueError(f"Action-chunk DTW artifact dataset {index} mismatch at {directory}")

        # Each row is (dataset index, episode ID, dataset row of the start frame).
        self._starts = np.load(directory / "starts.npy", allow_pickle=False)
        self._distances = np.load(self._distance_path, mmap_mode="r", allow_pickle=False)
        count = len(self._starts)
        if (
            self._starts.shape != (count, 3)
            or self._distances.shape != (count, count)
            or count != manifest["window_count"]
        ):
            raise ValueError(f"Action-chunk DTW artifact shape mismatch at {directory}")
        if set(self._starts[:, 0]) - selected:
            raise ValueError(f"Action-chunk DTW artifact contains an unexpected dataset at {directory}")
        for index, entry in entries.items():
            frame_rows = self._starts[self._starts[:, 0] == index, 2]
            if np.any((frame_rows < 0) | (frame_rows >= entry["length"])):
                raise ValueError(f"Action-chunk DTW artifact contains invalid start rows at {directory}")

        self.cutoff = distance_cutoff(self._distances, quantile)
        self._anchors = np.flatnonzero(np.any(self._distances <= self.cutoff, axis=1))

    def __len__(self) -> int:
        return len(self._anchors)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_distances"] = None
        return state

    def __getitem__(self, index: int):
        if self._distances is None:
            self._distances = np.load(self._distance_path, mmap_mode="r", allow_pickle=False)
        anchor = self._anchors[index]
        candidates = np.flatnonzero(self._distances[anchor] <= self.cutoff)
        partner = candidates[int(torch.randint(len(candidates), ()).item())]
        source_dataset, _, source_frame = self._starts[partner]
        target_dataset, _, target_frame = self._starts[anchor]
        return {
            "source": self._datasets[source_dataset][int(source_frame)],
            "target": self._datasets[target_dataset][int(target_frame)],
        }
