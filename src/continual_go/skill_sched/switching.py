from jaxtyping import ScalarLike, Int, Bool
import jax.numpy as jnp
import jax
from typing import Self
from . import SkillScheduler


class SwitchingSkillScheduler(SkillScheduler):
    value: Bool = True
    freq: Int[ScalarLike, ""] = 0
    step: Int[ScalarLike, ""] = 0

    def get(self) -> tuple[ScalarLike, Self]:
        value = jax.lax.cond(
            self.step % self.freq == 0,
            lambda: jnp.logical_not(self.value),
            lambda: self.value,
        )
        return value.astype(jnp.float32), self.replace(step=self.step + 1, value=value)
