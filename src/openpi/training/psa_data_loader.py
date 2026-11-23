"""BC and undirected-DTW paired loaders for policy-sensitive alignment."""

from __future__ import annotations

import jax

import openpi.models.model as _model
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
from openpi.training.multi_data_loader import MultiDataLoaderImpl
from openpi.training.multi_data_loader import create_multi_data_loader
from openpi.training.uot_data_loader import DTWPairedDataset


class PSAPairedDataLoader:
    """Expose both endpoint observations and action chunks from DTW pairs."""

    def __init__(self, torch_loader: _data_loader.TorchDataLoader):
        self._torch_loader = torch_loader

    def __iter__(self):
        for batch in self._torch_loader:
            yield (
                _model.Observation.from_dict(batch["source"]),
                batch["source"]["actions"],
                _model.Observation.from_dict(batch["target"]),
                batch["target"]["actions"],
            )


def create_psa_loaders(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding,
) -> tuple[MultiDataLoaderImpl, PSAPairedDataLoader]:
    """Build the unchanged BC stream and a paired stream from undirected DTW shards."""
    if config.psa is None or not config.psa.enabled:
        raise ValueError("The selected config does not enable PSA")
    if not isinstance(config.data, _config.MultiDataConfigFactory):
        raise TypeError("PSA co-training requires MultiDataConfigFactory")
    if config.psa.pair_batch_size % jax.device_count() != 0:
        raise ValueError("psa.pair_batch_size must be divisible by the number of JAX devices")

    data_configs = config.data.create_all(config.assets_dirs, config.model)
    weights = config.data.weights
    data_configs_and_weights = [
        (data_config, weights[index] if weights and index < len(weights) else 1.0)
        for index, data_config in enumerate(data_configs)
    ]
    bc_loader = create_multi_data_loader(
        config,
        data_configs_and_weights,
        sharding=sharding,
        shuffle=True,
    )

    datasets = []
    for data_config in data_configs:
        dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
        datasets.append(_data_loader.transform_dataset(dataset, data_config))

    paired_dataset = DTWPairedDataset(
        datasets,
        data_configs,
        config.psa.pair_info_dir,
        distance_cutoff=config.psa.dtw_distance_cutoff,
        distance_sharpness=config.psa.dtw_distance_sharpness,
        temporal_window=config.psa.temporal_window,
    )
    torch_loader = _data_loader.TorchDataLoader(
        paired_dataset,
        local_batch_size=config.psa.pair_batch_size // jax.process_count(),
        sharding=sharding,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed + 2,
    )
    return bc_loader, PSAPairedDataLoader(torch_loader)
