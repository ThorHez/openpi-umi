"""Policy-sensitive alignment on last-layer image KV or SigLIP tokens.

Uses JVP+VJP to construct a frozen-metric gradient for DTW-paired observations
without explicit Jacobians or second derivatives through the metric.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Literal

import jax
import jax.numpy as jnp

import openpi.models.model as _model

KVPair = tuple[jax.Array, jax.Array]
Latent = KVPair | jax.Array
LatentSource = Literal["last_kv", "siglip"]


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
    source: Latent,
    target: Latent,
    source_image_mask: jax.Array,
    target_image_mask: jax.Array,
) -> tuple[Latent, jax.Array]:
    if source_image_mask.shape[1] != target_image_mask.shape[1]:
        raise ValueError(
            f"Paired image token counts differ: {source_image_mask.shape[1]} != {target_image_mask.shape[1]}"
        )
    image_mask = jnp.logical_and(source_image_mask, target_image_mask)

    def masked_difference(source_value: jax.Array, target_value: jax.Array) -> jax.Array:
        broadcast_mask = image_mask.reshape(image_mask.shape + (1,) * (source_value.ndim - 2))
        return (source_value - target_value) * broadcast_mask

    return jax.tree.map(masked_difference, source, target), image_mask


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


def _tree_inner_product_per_sample(left: Latent, right: Latent) -> jax.Array:
    products = jax.tree.map(lambda x, y: jnp.sum(x * y, axis=tuple(range(1, x.ndim))), left, right)
    return sum(jax.tree.leaves(products))


def _masked_rms(value: jax.Array, mask: jax.Array) -> jax.Array:
    broadcast_count = math.prod(value.shape[2:])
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
    function: Callable[[Latent], jax.Array],
    latent: Latent,
    direction: Latent,
    model,
    observation: _model.Observation,
) -> tuple[jax.Array, Latent, jax.Array]:
    _, tangent_velocity = jax.jvp(function, (latent,), (direction,))
    weighted_tangent, energy = _action_metric(model, observation, tangent_velocity)
    _, pullback = jax.vjp(function, latent)
    metric_direction = pullback(weighted_tangent)[0]
    return tangent_velocity, metric_direction, energy


def _psa_endpoint(model, observation, noisy_actions, flow_time, latent_source: LatentSource):
    if latent_source == "siglip":
        prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
        prompt = observation.tokenized_prompt
        prompt_token_count = 0 if prompt is None else prompt.shape[1]
        image_token_count = prefix_tokens.shape[1] - prompt_token_count
        latent = prefix_tokens[:, :image_token_count]
        text_tokens = _stop_tree(prefix_tokens[:, image_token_count:])

        def cache_from_latent(image_tokens: jax.Array):
            tokens = jnp.concatenate((image_tokens, text_tokens), axis=1)
            return model.prefix_cache_from_embeddings(tokens, prefix_mask, prefix_ar_mask)

    else:
        prefix_cache, prefix_mask, image_token_count = model.encode_prefix_cache(observation)
        latent = _last_image_kv(prefix_cache, image_token_count)
        fixed_cache = _stop_tree(prefix_cache)

        def cache_from_latent(image_kv: KVPair):
            return _replace_last_image_kv(fixed_cache, image_kv)

    def velocity_from_latent(latent_value: Latent) -> jax.Array:
        return model.velocity_from_prefix_cache(
            observation, noisy_actions, flow_time, prefix_mask, cache_from_latent(latent_value)
        )

    return latent, prefix_mask[:, :image_token_count], velocity_from_latent


def compute_psa_alignment_loss(
    model,
    rng: jax.Array,
    source_observation: _model.Observation,
    source_actions: jax.Array,
    target_observation: _model.Observation,
    target_actions: jax.Array,
    *,
    train: bool,
    latent_source: LatentSource = "last_kv",
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the masked frozen-metric surrogate for a DTW paired batch."""
    if latent_source not in ("last_kv", "siglip"):
        raise ValueError(f"Unknown PSA latent source: {latent_source!r}")
    if not hasattr(model, "velocity_from_prefix_cache"):
        raise TypeError("PSA requires a Pi0 model exposing cached prefix/suffix helpers")
    if latent_source == "last_kv" and not hasattr(model, "encode_prefix_cache"):
        raise TypeError("Last-KV PSA requires a Pi0 model exposing encode_prefix_cache")
    if latent_source == "siglip" and not all(
        hasattr(model, method) for method in ("embed_prefix", "prefix_cache_from_embeddings")
    ):
        raise TypeError("SigLIP PSA requires a Pi0 model exposing prefix embedding and cache helpers")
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

    source_live, source_image_mask, source_function = _psa_endpoint(
        model, source_observation, source_noisy_actions, flow_time, latent_source
    )
    target_live, target_image_mask, target_function = _psa_endpoint(
        model, target_observation, target_noisy_actions, flow_time, latent_source
    )
    delta_live, latent_mask = _masked_latent_delta(source_live, target_live, source_image_mask, target_image_mask)
    delta_metric = _stop_tree(delta_live)

    source_tangent, source_metric_direction, source_energy = _endpoint_metric(
        source_function,
        _stop_tree(source_live),
        delta_metric,
        model,
        source_observation,
    )
    target_tangent, target_metric_direction, target_energy = _endpoint_metric(
        target_function,
        _stop_tree(target_live),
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
        "psa_surrogate": jax.lax.stop_gradient(surrogate),
        "psa_source_tangent_rms": jnp.sqrt(jnp.mean(jnp.square(source_tangent))),
        "psa_target_tangent_rms": jnp.sqrt(jnp.mean(jnp.square(target_tangent))),
    }
    if latent_source == "siglip":
        metrics["psa_dz_rms"] = _masked_rms(delta_live, latent_mask)
    else:
        metrics["psa_dk_rms"] = _masked_rms(delta_live[0], latent_mask)
        metrics["psa_dv_rms"] = _masked_rms(delta_live[1], latent_mask)
    return surrogate, metrics
