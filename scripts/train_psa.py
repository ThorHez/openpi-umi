"""Joint pi0.5 behavior cloning and last-layer prefix-KV PSA training."""
# ruff: noqa: E402

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import logging
import os
from pathlib import Path
import platform

from openpi.shared.runtime_paths import configure_training_cache

configure_training_cache()

import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.numpy as jnp
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
from openpi.training.psa import compute_psa_alignment_loss
from openpi.training.psa_data_loader import create_psa_loaders
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils

_train_path = Path(__file__).resolve().parent / "train.py"
_spec = importlib.util.spec_from_file_location("openpi_base_train", _train_path)
_train_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_train_module)
init_logging = _train_module.init_logging
init_wandb = _train_module.init_wandb
init_train_state = _train_module.init_train_state


def train_step(
    config: _config.TrainConfig,
    rng: jax.Array,
    state: training_utils.TrainState,
    bc_batch: tuple[_model.Observation, _model.Actions],
    pair_batch: tuple[
        _model.Observation,
        _model.Actions,
        _model.Observation,
        _model.Actions,
    ],
) -> tuple[training_utils.TrainState, dict[str, jax.Array]]:
    """Optimize the unchanged BC loss plus a frozen-metric PSA surrogate."""
    if config.psa is None:
        raise ValueError("Missing PSA config")
    model = nnx.merge(state.model_def, state.params)
    model.train()
    train_rng = jax.random.fold_in(rng, state.step)
    # Preserve the standard train.py BC RNG exactly; derive PSA randomness separately.
    bc_rng = train_rng
    psa_rng = jax.random.fold_in(train_rng, 0x505341)
    bc_observation, actions = bc_batch
    source_observation, source_actions, target_observation, target_actions = pair_batch

    def loss_fn(model):
        bc_loss = jnp.mean(model.compute_loss(bc_rng, bc_observation, actions, train=True))
        psa_surrogate, psa_metrics = compute_psa_alignment_loss(
            model,
            psa_rng,
            source_observation,
            source_actions,
            target_observation,
            target_actions,
            train=True,
        )
        total_loss = bc_loss + config.psa.alignment_weight * psa_surrogate
        return total_loss, {"bc_loss": bc_loss, "psa_surrogate": psa_surrogate, **psa_metrics}

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(model)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_trainable_params = optax.apply_updates(params, updates)
    nnx.update(model, new_trainable_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=training_utils.ema_merge_trees(state.ema_decay, state.ema_params, new_params),
        )

    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, value: value.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "bc_loss": aux["bc_loss"],
        "psa_true_energy": aux["psa_true_energy"],
        "psa_jvp_energy_source": aux["psa_jvp_energy_source"],
        "psa_jvp_energy_target": aux["psa_jvp_energy_target"],
        "psa_dk_rms": aux["psa_dk_rms"],
        "psa_dv_rms": aux["psa_dv_rms"],
        "psa_source_tangent_rms": aux["psa_source_tangent_rms"],
        "psa_target_tangent_rms": aux["psa_target_tangent_rms"],
        "psa_surrogate": aux["psa_surrogate"],
        "weighted_psa_surrogate": config.psa.alignment_weight * aux["psa_surrogate"],
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


def main(config: _config.TrainConfig) -> None:
    init_logging()
    logging.info("Running last-layer prefix-KV PSA co-training on: %s", platform.node())
    if config.psa is None or not config.psa.enabled:
        raise ValueError("Use a TrainConfig whose psa.enabled is true")
    if config.psa.kv_layer != -1 or config.psa.token_scope != "image":
        raise ValueError("The initial PSA implementation supports only the last image-prefix KV layer")
    if config.batch_size % jax.device_count() != 0:
        raise ValueError("batch_size must be divisible by the number of JAX devices")
    jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    bc_loader, pair_loader = create_psa_loaders(config, sharding=data_sharding)
    bc_iter, pair_iter = iter(bc_loader), iter(pair_loader)
    bc_batch, pair_batch = next(bc_iter), next(pair_iter)
    logging.info("BC batch:\n%s", training_utils.array_tree_to_info(bc_batch))
    logging.info("PSA pair batch:\n%s", training_utils.array_tree_to_info(pair_batch))

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, bc_loader)
    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    progress = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )
    infos = []
    for step in progress:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, bc_batch, pair_batch)
        infos.append(info)
        if step % config.log_interval == 0:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            metric_text = ", ".join(f"{key}={value:.4f}" for key, value in reduced.items())
            progress.write(f"Step {step}: {metric_text}")
            wandb.log(reduced, step=step)
            infos = []
        bc_batch, pair_batch = next(bc_iter), next(pair_iter)
        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, bc_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
