from jaxtyping import ScalarLike, Integer, Array, Float, PRNGKeyArray
from mctx import PolicyOutput
import jax
import jax.numpy as jnp
from . import SkillControl


def skill_to_temp(
    skill: jax.Array, temp_knots: jax.Array, perf_norm_knots: jax.Array
) -> jax.Array:
    """Translation between (linear) skill level and the AZ sampling temperature.

    IMPORTANT: Both inputs `temp_knots` and `perf_norm_knots` have to be monotically decreasing.
    """
    # clipping just in case
    return jnp.interp(jnp.clip(skill, 0, 1), perf_norm_knots, temp_knots)


class TemperatureSkillControl(SkillControl):
    temp_knots: jax.Array
    perf_knots: jax.Array

    def get_action(
        self,
        key: PRNGKeyArray,
        policy_output: PolicyOutput,
        legal_actions: Float[Array, " num_actions"],
        skill_level: ScalarLike,
    ) -> Integer[ScalarLike, ""]:
        """Returns the action to take according to the given skill level."""
        logits = jnp.log(policy_output.action_weights + 1e-8)
        scaled_logits = skill_level * logits
        scaled_logits = jnp.where(legal_actions, scaled_logits, -jnp.inf)
        action = jax.random.categorical(key, scaled_logits)
        return jnp.squeeze(action)
