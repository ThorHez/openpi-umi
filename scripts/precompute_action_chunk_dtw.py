"""Precompute symmetric distances between complete EEF windows for PSA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
from numba import get_num_threads
from numba import njit
from numba import prange
from numba import set_num_threads
import numpy as np

from openpi.training import config
from openpi.training.action_chunk_dtw import PAIRING
from openpi.training.action_chunk_dtw import SCHEMA_VERSION
from openpi.training.action_chunk_dtw import distance_cutoff
from openpi.training.dtw_features import extract_episodes
from scripts.precompute_dtw_pairs import _pairing_parameters_from_config


@njit
def chunk_distance(left, right):
    """Squared L2 DTW on block-scaled features, divided by the fixed horizon."""
    horizon = len(left)
    previous = np.full(horizon + 1, np.inf)
    current = np.empty(horizon + 1)
    previous[0] = 0.0
    for i in range(horizon):
        current[0] = np.inf
        for j in range(horizon):
            cost = 0.0
            for feature in range(left.shape[1]):
                delta = left[i, feature] - right[j, feature]
                cost += delta * delta
            current[j + 1] = cost + min(previous[j], previous[j + 1], current[j])
        previous, current = current, previous
    return previous[horizon] / horizon


@njit(parallel=True)
def compute_distances(windows, starts, allow_within, allow_cross, distances):
    for i in prange(len(windows)):
        distances[i, i] = np.inf
        for j in range(i + 1, len(windows)):
            same_dataset = starts[i, 0] == starts[j, 0]
            distance = np.inf
            if (same_dataset and allow_within and starts[i, 1] != starts[j, 1]) or (not same_dataset and allow_cross):
                distance = chunk_distance(windows[i], windows[j])
            distances[i, j] = distance
            distances[j, i] = distance


def collect_windows(parameters, horizon):
    windows, starts, datasets = [], [], []
    for dataset_index, repo_id in parameters["datasets"]:
        print(f"Loading dataset {dataset_index}: {repo_id}", flush=True)
        dataset = lerobot_dataset.LeRobotDataset(repo_id)
        datasets.append({"dataset_index": dataset_index, "repo_id": repo_id, "length": len(dataset)})
        for episode in extract_episodes(dataset, parameters["arm_features"], parameters["feature_blocks"]):
            blocks = list(episode["dtw_state"].values())
            # A squared L2 on the concatenation equals the mean of the blockwise MSEs.
            features = np.concatenate(
                [block / np.float32(np.sqrt(block.shape[1] * len(blocks))) for block in blocks], axis=1
            )
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite DTW features for {repo_id}, episode {episode['episode_index']}")
            for offset in range(len(features) - horizon + 1):
                windows.append(features[offset : offset + horizon])
                starts.append((dataset_index, episode["episode_index"], episode["indices"][offset]))
    if not windows:
        raise ValueError(f"No episode has a complete {horizon}-frame window")
    return np.stack(windows), np.asarray(starts, dtype=np.int64), datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--num-threads", type=int, default=min(8, get_num_threads()))
    args = parser.parse_args()

    psa = config.get_config(args.config_name).psa
    if psa is None or not psa.enabled or psa.pairing_mode != "action_chunk":
        parser.error("Select a config with PSA action_chunk pairing")
    if not 1 <= args.num_threads <= get_num_threads():
        parser.error(f"--num-threads must be in [1, {get_num_threads()}]")
    if psa.dtw_chunk_horizon < 1 or not 0.0 < psa.dtw_chunk_quantile <= 1.0:
        parser.error("Chunk horizon must be positive and quantile must be in (0, 1]")
    if not psa.pair_info_dir:
        parser.error("Set psa.pair_info_dir to a new output directory")

    parameters = _pairing_parameters_from_config(args.config_name)
    output_dir = Path(psa.pair_info_dir)
    if output_dir.exists():
        parser.error(f"{output_dir} already exists; use a new pair_info_dir to regenerate")

    set_num_threads(args.num_threads)
    windows, starts, datasets = collect_windows(parameters, psa.dtw_chunk_horizon)
    print(f"Computing DTW for {len(starts):,} windows with {args.num_threads} threads", flush=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir()
        distances = np.lib.format.open_memmap(
            staging / "distances.npy", mode="w+", dtype=np.float32, shape=(len(starts), len(starts))
        )
        scope = psa.pairing_scope
        compute_distances(windows, starts, scope != "cross_dataset", scope != "within_dataset", distances)
        cutoff = distance_cutoff(distances, psa.dtw_chunk_quantile)
        eligible = distances <= cutoff
        pair_count = int(np.count_nonzero(eligible) // 2)
        anchor_count = int(np.count_nonzero(eligible.any(axis=1)))
        distances.flush()
        del distances

        np.save(staging / "starts.npy", starts, allow_pickle=False)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "pairing": PAIRING,
            "pairing_scope": scope,
            "horizon": psa.dtw_chunk_horizon,
            "feature_blocks": parameters["feature_blocks"],
            "arm_features": parameters["arm_features"],
            "datasets": datasets,
            "window_count": len(starts),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)

    print(f"Saved {output_dir}")
    print(
        f"Quantile {psa.dtw_chunk_quantile:g}: cutoff={cutoff:.9g}, "
        f"{anchor_count:,} eligible anchors and {pair_count:,} unordered window pairs"
    )


if __name__ == "__main__":
    main()
