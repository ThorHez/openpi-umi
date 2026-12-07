"""CLASS's DTW-weighted batch contrastive objective."""

import jax
import jax.numpy as jnp


def compute_class_loss(model, rng, observation, weights, *, temperature: float):
    """Predict the row-normalized DTW weights from SigLIP cosine similarities."""
    camera_features = model.encode_visual_features(rng, observation, train=True)
    features = jnp.concatenate([camera_features[name] for name in sorted(camera_features)], axis=-1)
    squared_norm = jnp.sum(jnp.square(features), axis=-1, keepdims=True)
    features *= jax.lax.rsqrt(jnp.maximum(squared_norm, 1e-12))
    logits = (features @ features.T) / temperature
    diagonal = jnp.eye(logits.shape[0], dtype=bool)
    log_denominator = jax.nn.logsumexp(jnp.where(diagonal, -jnp.inf, logits), axis=1)
    log_prob = jnp.where(diagonal, 0.0, logits - log_denominator[:, None])

    weights = jnp.where(diagonal, 0.0, weights)
    weight_sum = jnp.sum(weights, axis=1)
    valid = weight_sum > 0
    row_loss = -jnp.sum(weights * log_prob, axis=1) / jnp.where(valid, weight_sum, 1.0)
    loss = jnp.sum(row_loss) / jnp.maximum(jnp.sum(valid), 1)
    return loss, {
        "class_loss": loss,
        "class_valid_anchor_fraction": jnp.mean(valid.astype(jnp.float32)),
        "class_positives_per_anchor": jnp.mean(jnp.sum(weights > 0, axis=1)),
    }
