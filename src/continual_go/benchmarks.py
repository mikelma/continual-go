from .game import ContinualGo
from .skill_sched.harmonic import HarmonicSkillScheduler
from .skill_sched.interp import InterpolatedSkillScheduler
from .skill_control.temperature import TemperatureSkillControl
import jax.numpy as jnp


# NOTE these are the data points used to interpolate between linear skill level and sampling temperature. These are unique for each model.
#
# fmt: off
model_9c5a0_knots = dict(
    temp_knots=jnp.asarray([0.0333, 0.0666, 0.1, 0.1333, 0.1666, 0.2, 0.2333, 0.2666, 0.3, 0.3333, 0.3666, 0.4, 0.4333, 0.4666, 0.5, 0.5333, 0.5666, 0.6, 0.6333, 0.6666, 0.7, 0.7333, 0.7666, 0.8, 0.8333, 0.8666, 0.9, 0.9333, 0.9666, 1.0])[::-1],
    perf_knots = jnp.asarray([93.5, 87.5, 84.0, 79.5, 72.5, 66.5, 57.0, 50.0, 40.0, 32.5, 28.0, 21.0, 18.0, 15.5, 13.0, 10.0, 8.0, 6.25, 6.25, 5.0, 4.75, 4.75, 4.75, 4.75, 3.9, 3.9, 3.9, 3.9, 3.9, 2.0])[::-1],
)
model_e0038_knots = dict(
    temp_knots=jnp.asarray([0.0333, 0.0666, 0.1, 0.1333, 0.1666, 0.2, 0.2333, 0.2666, 0.3, 0.3333, 0.3666, 0.4, 0.4333, 0.4666, 0.5, 0.5333, 0.5666, 0.6, 0.6333, 0.6666, 0.7, 0.7333, 0.7666, 0.8, 0.8333, 0.8666, 0.9, 0.9333, 0.9666, 1.0])[::-1],
    perf_knots=jnp.asarray([220.5, 207.0, 203.0, 195.5, 178.5, 168.5, 155.5, 140.5, 131.5, 121.0, 109.5, 99.0, 93.0, 86.0, 73.0, 67.5, 62.0, 54.5, 54.5, 49.0, 44.0, 40.166666666666664, 40.166666666666664, 40.166666666666664, 29.5, 29.5, 28.5, 26.666666666666668, 26.666666666666668, 26.666666666666668])[::-1]
)
# fmt: on


BENCHMARKS = {
    # y=0 until x=3e5, then sudden increase to y=1 and y=0 again for 4e5
    "9x9-k16-A": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.array([0, 3e5, 3.1e5, 3.5e5, 3.9e5, 4e5, 5e5]),
            ys=jnp.array([0, 0, 0.2, 1, 0.2, 0, 0]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # similar to 9x9-k16-A1M but scaled to 1M timesteps
    "9x9-k16-A1M": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.array([0, 5e5, 5.1e5, 7.5e5, 7.6e5, 1e6]),
            ys=jnp.array([0, 0, 1, 1, 0, 0]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # y=1 until x=2.5e5, then y=0 for the rest of the steps
    "9x9-k16-B": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.array([0, 2.5e5, 2.51e5, 5e5]),
            ys=jnp.array([1, 1, 0, 0]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # similar to 9x9-k16-B but scaled to 1M timesteps
    "9x9-k16-B1M": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.array([0, 5e5, 5.1e5, 1e6]),
            ys=jnp.array([1, 1, 0, 0]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # increasing skill level in oscillations that go up to y=0.26
    "9x9-k16-C": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([126229, 160243, 652033, 356959, 998909]),
            amps=jnp.array([0.1, 0.8, 0.8, 1, 1]),
            mul_amp=0.0000005,
            phases=jnp.asarray(0.0),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # "predictable" periodic skill level with two frequencies (small init ramp)
    "9x9-k16-D2M": dict(
        size=9,
        k=16,
        opponent_path="https://zenodo.org/records/23078271/files/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([100000, 250000]),
            amps=jnp.array([1.0, 1.0]),
            mul_amp=2e-06,
            phases=jnp.asarray(0.0),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    # "unpredictable" smooth skill level (small init ramp)
    "19x19-k100-D5M": dict(
        size=19,
        k=100,
        opponent_path="https://zenodo.org/records/24722384/files/az_19x19_k100_1.ckpt",
        model_sha="e00381760723e6a1597d0abe84862d2ef36d66f9f71b87457475206c0dd6c87f",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([271828, 618034, 987654, 1732051]),
            amps=jnp.array([1.0, 1.0, 1.6, 1.0]),
            mul_amp=0.000001,
            phases=jnp.array([73123, 281941, 41723, 391827]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_e0038_knots,
        opponent_config=dict(num_simulations=8),
    ),
}


def get_benchmark(name: str, **kwargs):
    cfg = BENCHMARKS[name]

    bench_args = dict(
        size=cfg["size"],
        k=cfg["k"],
        opponent_path=cfg["opponent_path"],
        model_sha=cfg["model_sha"],
        skill_sched=cfg["skill_sched_class"](**cfg["skill_sched_kwargs"]),  # ty: ignore
        skill_control=cfg["skill_control_class"](**cfg["skill_control_kwargs"]),  # ty: ignore
        opponent_config=cfg["opponent_config"],
    )

    game = ContinualGo.create(**dict(bench_args, **kwargs))

    return game
