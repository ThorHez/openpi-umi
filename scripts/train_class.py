"""Joint pi0.5 behavior cloning and CLASS alignment on SigLIP image features."""
# ruff: noqa: E402

import dataclasses
import functools
import logging
import math
import os

from openpi.shared.runtime_paths import configure_training_cache

configure_training_cache()

import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.numpy as jnp
import optax
import tqdm_loggable.auto as tqdm
import wandb

from openpi.models import pi0_config
from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import data_loader
from openpi.training import sharding
from openpi.training import utils as training_utils
from openpi.training.class_alignment import compute_class_loss
from openpi.training.class_data_loader import create_class_loader
from openpi.training.multi_data_loader import create_multi_data_loader
from scripts.train import init_logging
from scripts.train import init_train_state
from scripts.train import init_wandb


def train_step(config, rng, state, bc_batch, contrastive_batch):
    settings = config.class_alignment
    model = nnx.merge(state.model_def, state.params)
    model.train()
    bc_rng = jax.random.fold_in(rng, state.step)
    class_rng = jax.random.fold_in(bc_rng, 0x434C4153)
    bc_observation, actions = bc_batch
    class_observation, weights = contrastive_batch

    def loss_fn(model):
        bc_loss = jnp.mean(model.compute_loss(bc_rng, bc_observation, actions, train=True))
        class_loss, class_metrics = compute_class_loss(
            model, class_rng, class_observation, weights, temperature=settings.temperature
        )
        weighted_class_loss = settings.alignment_weight * class_loss
        return bc_loss + weighted_class_loss, {
            "bc_loss": bc_loss,
            "weighted_class_loss": weighted_class_loss,
            **class_metrics,
        }

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, metrics), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(model)
    params = state.params.filter(config.trainable_filter)
    updates, opt_state = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    params = nnx.state(model)
    ema_params = state.ema_params
    if state.ema_decay is not None:
        ema_params = training_utils.ema_merge_trees(state.ema_decay, ema_params, params)
    state = dataclasses.replace(state, step=state.step + 1, params=params, opt_state=opt_state, ema_params=ema_params)
    return state, {"loss": loss, "grad_norm": optax.global_norm(grads), **metrics}


def main(config: _config.TrainConfig):
    settings = config.class_alignment
    if settings is None or not isinstance(config.model, pi0_config.Pi0Config) or not config.model.pi05:
        raise ValueError("Select a pi0.5 training config with CLASS alignment settings")
    if isinstance(config.data, _config.MultiDataConfigFactory) and len(config.data.datasets) != 1:
        raise ValueError("CLASS alignment expects a single dataset and its within-dataset DTW artifact")
    if not 0 < settings.dist_quantile <= 1:
        raise ValueError("CLASS dist_quantile must be in (0, 1]")
    if not math.isfinite(settings.temperature) or settings.temperature <= 0:
        raise ValueError("CLASS temperature must be finite and positive")
    if not math.isfinite(settings.alignment_weight) or settings.alignment_weight < 0:
        raise ValueError("CLASS alignment_weight must be finite and nonnegative")

    logging.basicConfig()
    init_logging()
    device_count = jax.device_count()
    if settings.batch_size < 2 or settings.batch_size % device_count or config.batch_size % device_count:
        raise ValueError(
            "Both batch sizes must be divisible by the device count; CLASS batch must have at least 2 rows"
        )
    jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])
    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    if isinstance(config.data, _config.MultiDataConfigFactory):
        (data_config,) = config.data.create_all(config.assets_dirs, config.model)
        weight = config.data.weights[0] if config.data.weights else 1.0
        bc_loader = create_multi_data_loader(config, [(data_config, weight)], sharding=data_sharding, shuffle=True)
    else:
        bc_loader = data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    class_iter = create_class_loader(config, sharding=data_sharding)
    bc_iter = iter(bc_loader)
    bc_batch, class_batch = next(bc_iter), next(class_iter)

    manager, resuming = checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=config.overwrite, resume=config.resume
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    state, state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(state)
    if resuming:
        state = checkpoints.restore_state(manager, state, bc_loader)

    step_fn = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated, state_sharding, data_sharding, data_sharding),
        out_shardings=(state_sharding, replicated),
        donate_argnums=(1,),
    )
    start_step = int(state.step)
    progress = tqdm.tqdm(range(start_step, config.num_train_steps), initial=start_step, total=config.num_train_steps)
    infos = []
    for step in progress:
        with sharding.set_mesh(mesh):
            state, info = step_fn(train_rng, state, bc_batch, class_batch)
        infos.append(info)
        last_step = step == config.num_train_steps - 1
        if step % config.log_interval == 0 or last_step:
            metrics = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            progress.write(f"Step {step}: " + ", ".join(f"{key}={value:.6g}" for key, value in metrics.items()))
            if config.wandb_enabled:
                wandb.log(metrics, step=step)
            infos.clear()
        if (step % config.save_interval == 0 and step > start_step) or last_step:
            checkpoints.save_state(manager, state, bc_loader, step)
        if not last_step:
            bc_batch, class_batch = next(bc_iter), next(class_iter)

    manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli(class_only=True))
