"""Policy-sensitive alignment on the last-layer image prefix KV cache.

The DTW loader supplies paired observations. This module treats the final
joint-attention layer's image-prefix K/V tensors as the policy interface and
uses JVP+VJP to construct a frozen-metric gradient without explicit Jacobians
or second derivatives through the metric.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

import openpi.models.model as _model

KVPair = tuple[jax.Array, jax.Array]


def _stop_tree(tree):
    return jax.tree.map(jax.lax.stop_gradient, tree)


def _last_image_kv(prefix_cache, image_token_count: int) -> KVPair:
    key_cache, value_cache = prefix_cache
    return (
        key_cache[-1, :, :image_token_count],
        value_cache[-1, :, :image_token_count],
    )


def _replace_last_image_kv(prefix_cache, image_kv: KVPair) -> tuple[jax.Array, jax.Array]:
    key_cache, value_cache = prefix_cache
    image_key, image_value = image_kv
    image_token_count = image_key.shape[1]
    return (
        key_cache.at[-1, :, :image_token_count].set(image_key),
        value_cache.at[-1, :, :image_token_count].set(image_value),
    )


def _masked_latent_delta(
    source_kv: KVPair,
    target_kv: KVPair,
    source_prefix_mask: jax.Array,
    target_prefix_mask: jax.Array,
) -> tuple[KVPair, jax.Array]:
    image_token_count = source_kv[0].shape[1]
    image_mask = jnp.logical_and(
        source_prefix_mask[:, :image_token_count],
        target_prefix_mask[:, :image_token_count],
    )
    broadcast_mask = image_mask[:, :, None, None]
    delta = jax.tree.map(lambda source, target: (source - target) * broadcast_mask, source_kv, target_kv)
    return delta, broadcast_mask


def _action_metric(
    model,
    observation: _model.Observation,
    tangent_velocity: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return W u and per-sample u^T W u using the repository action mask."""
    action_mask = observation.action_loss_mask
    if action_mask is None and model.action_loss_mask is not None:
        action_mask = jnp.asarray(model.action_loss_mask, dtype=tangent_velocity.dtype)
    if action_mask is None:
        action_mask = jnp.ones((tangent_velocity.shape[0], tangent_velocity.shape[-1]))
    action_mask = jnp.asarray(action_mask, dtype=tangent_velocity.dtype)
    if action_mask.ndim == 1:
        action_mask = jnp.broadcast_to(action_mask, (tangent_velocity.shape[0], action_mask.shape[0]))
    action_mask = action_mask[:, None, :]
    valid_elements = jnp.sum(action_mask, axis=(-2, -1)) * tangent_velocity.shape[-2]
    valid_elements = jnp.maximum(valid_elements, 1.0)
    weighted_tangent = tangent_velocity * action_mask / valid_elements[:, None, None]
    energy = jnp.sum(tangent_velocity * weighted_tangent, axis=(-2, -1))
    return weighted_tangent, energy


def _tree_inner_product_per_sample(left: KVPair, right: KVPair) -> jax.Array:
    products = [jnp.sum(x * y, axis=tuple(range(1, x.ndim))) for x, y in zip(left, right, strict=True)]
    return sum(products)


def _masked_rms(value: jax.Array, mask: jax.Array) -> jax.Array:
    broadcast_count = value.shape[-2] * value.shape[-1]
    denominator = jnp.maximum(jnp.sum(mask) * broadcast_count, 1.0)
    return jnp.sqrt(jnp.sum(jnp.square(value)) / denominator)


def _sample_paired_flow_states(
    rng: jax.Array,
    source_actions: jax.Array,
    target_actions: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Use common flow noise/time so the undirected pair estimate is symmetric."""
    noise_rng, time_rng = jax.random.split(rng)
    noise = jax.random.normal(noise_rng, source_actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, source_actions.shape[:-2]) * 0.999 + 0.001
    time_expanded = time[..., None, None]
    source_noisy_actions = time_expanded * noise + (1.0 - time_expanded) * source_actions
    target_noisy_actions = time_expanded * noise + (1.0 - time_expanded) * target_actions
    return source_noisy_actions, target_noisy_actions, time


def _endpoint_metric(
    function: Callable[[KVPair], jax.Array],
    latent: KVPair,
    direction: KVPair,
    model,
    observation: _model.Observation,
) -> tuple[jax.Array, KVPair, jax.Array]:
    _, tangent_velocity = jax.jvp(function, (latent,), (direction,))
    weighted_tangent, energy = _action_metric(model, observation, tangent_velocity)
    _, pullback = jax.vjp(function, latent)
    metric_direction = pullback(weighted_tangent)[0]
    return tangent_velocity, metric_direction, energy


def compute_psa_alignment_loss(
    model,
    rng: jax.Array,
    source_observation: _model.Observation,
    source_actions: jax.Array,
    target_observation: _model.Observation,
    target_actions: jax.Array,
    *,
    train: bool,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the masked frozen-metric surrogate for a DTW paired batch."""
    if not hasattr(model, "encode_prefix_cache") or not hasattr(model, "velocity_from_prefix_cache"):
        raise TypeError("PSA requires a Pi0 model exposing cached prefix/suffix helpers")
    if source_actions.shape != target_actions.shape:
        raise ValueError(f"Paired action shapes differ: {source_actions.shape} != {target_actions.shape}")

    source_preprocess_rng, target_preprocess_rng, flow_rng = jax.random.split(rng, 3)
    source_observation = _model.preprocess_observation(source_preprocess_rng, source_observation, train=train)
    target_observation = _model.preprocess_observation(target_preprocess_rng, target_observation, train=train)
    source_noisy_actions, target_noisy_actions, flow_time = _sample_paired_flow_states(
        flow_rng,
        source_actions,
        target_actions,
    )

    source_cache, source_prefix_mask, source_image_tokens = model.encode_prefix_cache(source_observation)
    target_cache, target_prefix_mask, target_image_tokens = model.encode_prefix_cache(target_observation)
    if source_image_tokens != target_image_tokens:
        raise ValueError(f"Paired image token counts differ: {source_image_tokens} != {target_image_tokens}")

    source_live = _last_image_kv(source_cache, source_image_tokens)
    target_live = _last_image_kv(target_cache, target_image_tokens)
    delta_live, latent_mask = _masked_latent_delta(
        source_live,
        target_live,
        source_prefix_mask,
        target_prefix_mask,
    )

    source_metric = _stop_tree(source_live)
    target_metric = _stop_tree(target_live)
    delta_metric = _stop_tree(delta_live)
    source_cache_metric = _stop_tree(source_cache)
    target_cache_metric = _stop_tree(target_cache)

    def source_function(image_kv: KVPair) -> jax.Array:
        cache = _replace_last_image_kv(source_cache_metric, image_kv)
        return model.velocity_from_prefix_cache(
            source_observation,
            source_noisy_actions,
            flow_time,
            source_prefix_mask,
            cache,
        )

    def target_function(image_kv: KVPair) -> jax.Array:
        cache = _replace_last_image_kv(target_cache_metric, image_kv)
        return model.velocity_from_prefix_cache(
            target_observation,
            target_noisy_actions,
            flow_time,
            target_prefix_mask,
            cache,
        )

    source_tangent, source_metric_direction, source_energy = _endpoint_metric(
        source_function,
        source_metric,
        delta_metric,
        model,
        source_observation,
    )
    target_tangent, target_metric_direction, target_energy = _endpoint_metric(
        target_function,
        target_metric,
        delta_metric,
        model,
        target_observation,
    )

    frozen_gradient = jax.tree.map(
        lambda source, target: jax.lax.stop_gradient(source + target),
        source_metric_direction,
        target_metric_direction,
    )
    surrogate_per_sample = _tree_inner_product_per_sample(frozen_gradient, delta_live)
    surrogate = jnp.mean(surrogate_per_sample)

    metrics = {
        "psa_true_energy": jnp.mean(0.5 * source_energy + 0.5 * target_energy),
        "psa_jvp_energy_source": jnp.mean(source_energy),
        "psa_jvp_energy_target": jnp.mean(target_energy),
        "psa_dk_rms": _masked_rms(delta_live[0], latent_mask),
        "psa_dv_rms": _masked_rms(delta_live[1], latent_mask),
        "psa_surrogate": jax.lax.stop_gradient(surrogate),
        "psa_source_tangent_rms": jnp.sqrt(jnp.mean(jnp.square(source_tangent))),
        "psa_target_tangent_rms": jnp.sqrt(jnp.mean(jnp.square(target_tangent))),
    }
    return surrogate, metrics
