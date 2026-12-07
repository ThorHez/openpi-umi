"""Random-window batches with CLASS soft labels from an existing DTW artifact."""

import json
import logging
from pathlib import Path

import jax
import numpy as np
import torch

from openpi.models import model as _model
from openpi.training import action_chunk_dtw
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


class _WindowDataset:
    def __init__(self, dataset, start_rows):
        self.dataset = dataset
        self.start_rows = start_rows

    def __len__(self):
        return len(self.start_rows)

    def __getitem__(self, index):
        return index, self.dataset[int(self.start_rows[index])]


class _DTWWeights:
    def __init__(self, distances, quantile: float):
        self.distances = distances
        # Rank finite unordered pairs globally, before drawing any training batch.
        rows = [distances[i, i + 1 :] for i in range(len(distances) - 1)]
        counts = [np.count_nonzero(np.isfinite(row)) for row in rows]
        pair_count = sum(counts)
        keep_count = int(quantile * pair_count)
        if keep_count < 1:
            raise ValueError("CLASS DTW quantile retains no finite window pairs")

        values = np.empty(pair_count, dtype=distances.dtype)
        offset = 0
        for row, count in zip(rows, counts, strict=True):
            values[offset : offset + count] = row[np.isfinite(row)]
            offset += count
        values.partition(keep_count - 1)
        self.nearest = np.sort(values[:keep_count])
        logging.info("CLASS DTW retained %d of %d finite pairs", keep_count, pair_count)

    def batch_weights(self, indices):
        distances = self.distances[np.ix_(indices, indices)]
        # Give equal distances equal weight. The right rank gives a boundary tie zero
        # weight when the retained range contains more than one distance.
        ranks = np.searchsorted(self.nearest, distances, side="right") - 1
        weights = np.maximum(1.0 - ranks / max(len(self.nearest) - 1, 1), 0.0)
        positive = np.isfinite(distances) & (distances <= self.nearest[-1])
        positive &= indices[:, None] != indices[None, :]
        return np.where(positive, weights, 0.0).astype(np.float32)


def create_class_loader(config: _config.TrainConfig, *, sharding: jax.sharding.Sharding):
    settings = config.class_alignment
    if settings is None:
        raise ValueError("Missing CLASS alignment settings")
    data_config = config.data.create(config.assets_dirs, config.model)
    directory = Path(settings.pair_info_dir)
    with (directory / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    expected = {
        "schema_version": action_chunk_dtw.SCHEMA_VERSION,
        "pairing": action_chunk_dtw.PAIRING,
        "pairing_scope": "within_dataset",
        "horizon": config.model.action_horizon,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"CLASS DTW artifact {field} mismatch at {directory}: expected {value!r}")

    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    entries = manifest["datasets"]
    if (
        len(entries) != 1
        or entries[0]["dataset_index"] != 0
        or data_config.repo_id is None
        or Path(entries[0]["repo_id"]).resolve() != Path(data_config.repo_id).resolve()
        or entries[0]["length"] != len(dataset)
    ):
        raise ValueError(f"CLASS DTW artifact does not match the single training dataset at {directory}")

    starts = np.load(directory / "starts.npy", allow_pickle=False)
    distances = np.load(directory / "distances.npy", mmap_mode="r", allow_pickle=False)
    count = manifest["window_count"]
    if starts.shape != (count, 3) or distances.shape != (count, count):
        raise ValueError(f"CLASS DTW artifact shape mismatch at {directory}")
    start_rows = starts[:, 2]
    if np.any(starts[:, 0] != 0) or np.any((start_rows < 0) | (start_rows >= len(dataset))):
        raise ValueError(f"CLASS DTW artifact contains invalid start rows at {directory}")

    weights = _DTWWeights(distances, settings.dist_quantile)
    windows = _WindowDataset(_data_loader.transform_dataset(dataset, data_config), start_rows)
    generator = torch.Generator().manual_seed(config.seed + 2)
    sampler = torch.utils.data.RandomSampler(windows, replacement=True, generator=generator)
    loader = _data_loader.TorchDataLoader(
        windows,
        local_batch_size=settings.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed + 2,
        framework="pytorch",
    )

    for indices, batch in loader:
        # CLASS consumes images only. Keep state for the shared observation preprocessing.
        observation = {key: batch[key] for key in ("image", "image_mask", "state")}
        observation, batch_weights = jax.tree.map(
            lambda value: jax.make_array_from_process_local_data(sharding, np.asarray(value)),
            (observation, weights.batch_weights(np.asarray(indices))),
        )
        yield _model.Observation.from_dict(observation), batch_weights
