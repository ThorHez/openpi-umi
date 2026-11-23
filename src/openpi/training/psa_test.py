import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models.pi0 import make_attn_mask
from openpi.training import config as _training_config
from openpi.training.psa import compute_psa_alignment_loss


def _dummy_config() -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=4,
        max_token_len=8,
        action_loss_mask=(1.0,) * 6 + (0.0,) * 2,
    )


def test_cached_suffix_velocity_matches_joint_forward():
    config = _dummy_config()
    model = config.create(jax.random.key(0))
    observation = _model.preprocess_observation(None, config.fake_obs(1), train=False)
    actions = config.fake_act(1)
    noise = jax.random.normal(jax.random.key(1), actions.shape)
    time = jnp.asarray([0.37], dtype=jnp.float32)
    noisy_actions = time[:, None, None] * noise + (1.0 - time[:, None, None]) * actions

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, noisy_actions, time)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attention_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_output), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=attention_mask,
        positions=positions,
        adarms_cond=[None, adarms_cond],
    )
    joint_velocity = model.action_out_proj(suffix_output[:, -model.action_horizon :])

    prefix_cache, cached_prefix_mask, image_token_count = model.encode_prefix_cache(observation)
    cached_velocity = model.velocity_from_prefix_cache(
        observation,
        noisy_actions,
        time,
        cached_prefix_mask,
        prefix_cache,
    )

    assert image_token_count > 0
    assert prefix_cache[0].shape[0] == 4
    assert jnp.allclose(joint_velocity, cached_velocity, atol=2e-3, rtol=2e-3)


def test_identical_pair_has_zero_psa_direction():
    config = _dummy_config()
    model = config.create(jax.random.key(2))
    observation = config.fake_obs(1)
    actions = config.fake_act(1)

    surrogate, metrics = compute_psa_alignment_loss(
        model,
        jax.random.key(3),
        observation,
        actions,
        observation,
        actions,
        train=False,
    )

    assert jnp.isclose(surrogate, 0.0, atol=1e-6)
    assert jnp.isclose(metrics["psa_true_energy"], 0.0, atol=1e-6)
    assert jnp.isclose(metrics["psa_dk_rms"], 0.0, atol=1e-6)
    assert jnp.isclose(metrics["psa_dv_rms"], 0.0, atol=1e-6)


def test_psa_surrogate_outer_parameter_gradient_is_finite():
    """The stopped JVP+VJP metric must not request second derivatives."""
    config = _dummy_config()
    model = config.create(jax.random.key(4))
    source_observation = config.fake_obs(1)
    target_observation = config.fake_obs(1)
    first_image_key = next(key for key in _model.IMAGE_KEYS if key in target_observation.images)
    target_images = dict(target_observation.images)
    target_images[first_image_key] = -jnp.ones_like(target_images[first_image_key])
    target_observation = dataclasses.replace(target_observation, images=target_images)
    source_actions = config.fake_act(1)
    target_actions = source_actions.at[:, 0, 0].set(0.25)

    def loss_fn(candidate_model):
        surrogate, _ = compute_psa_alignment_loss(
            candidate_model,
            jax.random.key(5),
            source_observation,
            source_actions,
            target_observation,
            target_actions,
            train=False,
        )
        return surrogate

    diff_state = nnx.DiffState(0, nnx.Param)
    loss, gradients = nnx.value_and_grad(loss_fn, argnums=diff_state)(model)
    gradient_leaves = jax.tree.leaves(gradients)

    assert jnp.isfinite(loss)
    assert gradient_leaves
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in gradient_leaves)


def test_frozen_metric_surrogate_has_expected_first_order_gradient():
    target = jnp.asarray([1.0])

    def frozen_surrogate(live_latent):
        metric_latent = jax.lax.stop_gradient(live_latent)
        live_delta = live_latent - target
        metric_delta = jax.lax.stop_gradient(live_delta)

        def nonlinear_policy(latent):
            return latent**2

        _, tangent = jax.jvp(nonlinear_policy, (metric_latent,), (metric_delta,))
        _, pullback = jax.vjp(nonlinear_policy, metric_latent)
        metric_direction = jax.lax.stop_gradient(pullback(tangent)[0])
        return jnp.vdot(metric_direction, live_delta)

    latent = jnp.asarray([2.0])
    # delta=1, J=4, so J^T J delta=16. The stopped metric contributes no
    # derivative of J; the surrogate gradient is exactly that frozen direction.
    assert jnp.allclose(jax.grad(frozen_surrogate)(latent), jnp.asarray([16.0]))


def test_registered_psa_config_is_standalone():
    config = _training_config.get_config("openpi_tablecloth_generalization_v0_psa_last_kv")
    base = _training_config.get_config("openpi_tablecloth_generalization_v0")

    assert config.uot is None
    assert config.psa is not None and config.psa.enabled
    assert len(config.data.datasets) == 10
    assert config.data.weights == [1.0] * 10
    assert [dataset.repo_id for dataset in config.data.datasets] == [dataset.repo_id for dataset in base.data.datasets]
    assert config.psa.pair_info_dir.endswith("openpi_tablecloth_generalization_v0_all_pairs")
    assert config.psa.dtw_distance_cutoff == 0.009
    assert config.psa.dtw_distance_sharpness == 1000.0
