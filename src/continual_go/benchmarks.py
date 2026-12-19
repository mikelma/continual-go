from .game import ContinualGo
from .skill_sched.harmonic import HarmonicSkillScheduler
from .skill_sched.interp import InterpolatedSkillScheduler
from .skill_sched.switching import SwitchingSkillScheduler
from .skill_control.temperature import TemperatureSkillControl
import jax.numpy as jnp


# NOTE these are the data points used to interpolate between linear skill level and sampling temperature. These are unique for each model.
#
# fmt: off
model_9c5a0_knots = dict(
    temp_knots=jnp.asarray([0.0333, 0.0666, 0.1, 0.1333, 0.1666, 0.2, 0.2333, 0.2666, 0.3, 0.3333, 0.3666, 0.4, 0.4333, 0.4666, 0.5, 0.5333, 0.5666, 0.6, 0.6333, 0.6666, 0.7, 0.7333, 0.7666, 0.8, 0.8333, 0.8666, 0.9, 0.9333, 0.9666, 1.0])[::-1],
    perf_knots = jnp.asarray([93.5, 87.5, 84.0, 79.5, 72.5, 66.5, 57.0, 50.0, 40.0, 32.5, 28.0, 21.0, 18.0, 15.5, 13.0, 10.0, 8.0, 6.25, 6.25, 5.0, 4.75, 4.75, 4.75, 4.75, 3.9, 3.9, 3.9, 3.9, 3.9, 2.0])[::-1],
)
model_60d0c_knots = dict(
    temp_knots=jnp.asarray([0.0333, 0.0666, 0.1, 0.1333, 0.1666, 0.2, 0.2333, 0.2666, 0.3, 0.3333, 0.3666, 0.4, 0.4333, 0.4666, 0.5, 0.5333, 0.5666, 0.6, 0.6333, 0.6666, 0.7, 0.7333, 0.7666, 0.8, 0.8333, 0.8666, 0.9, 0.9333, 0.9666, 1.0])[::-1],
    perf_knots = jnp.asarray([382.5, 366.0, 356.0, 340.0, 324.5, 313.0, 289.5, 283.5, 270.0, 249.5, 228.5, 213.0, 192.5, 170.5, 155.0, 151.0, 130.0, 116.0, 106.5, 91.5, 89.5, 80.5, 79.0, 79.0, 73.5, 72.5, 69.0, 64.0, 64.0, 54.5])[::-1],
)
model_e0038_knots = dict(
    temp_knots=jnp.asarray([0.0333, 0.0666, 0.1, 0.1333, 0.1666, 0.2, 0.2333, 0.2666, 0.3, 0.3333, 0.3666, 0.4, 0.4333, 0.4666, 0.5, 0.5333, 0.5666, 0.6, 0.6333, 0.6666, 0.7, 0.7333, 0.7666, 0.8, 0.8333, 0.8666, 0.9, 0.9333, 0.9666, 1.0])[::-1],
    perf_knots=jnp.asarray([469.0, 449.0, 432.0, 409.5, 386.5, 342.0, 327.5, 307.0, 268.0, 258.5, 246.5, 212.0, 195.0, 178.5, 162.5, 145.5, 145.5, 126.75, 126.75, 108.25, 108.25, 83.66666666666667, 83.66666666666667, 83.66666666666667, 67.0, 60.0, 58.0, 54.666666666666664, 54.666666666666664, 54.666666666666664])[::-1]
)
# fmt: on


BENCHMARKS = {
    "9x9-k16-A": dict(
        size=9,
        k=16,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.array([0, 2.5e5, 2.51e5, 3.99e5, 4e5, 5e5]),
            ys=jnp.array([0, 0, 1, 1, 0, 0]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    "9x9-k16-B": dict(
        size=9,
        k=16,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_9x9_k16_1.ckpt",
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
    "9x9-k16-D2M": dict(
        size=9,
        k=16,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([100000, 250000]),
            amps=jnp.array([1.08, 1.08]),
            mul_amp=2e-06,
            phases=jnp.asarray(0.0),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    "9x9-k16-S5M": dict(
        size=9,
        k=16,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_9x9_k16_1.ckpt",
        model_sha="9c5a0bd78505f9f2b7e7de23807e77ca4ffa269170efe57bb1ea846c9522b855",
        skill_sched_class=SwitchingSkillScheduler,
        skill_sched_kwargs=dict(
            freq=200_000,
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_9c5a0_knots,
        opponent_config=dict(num_simulations=8),
    ),
    "13x13-k35-D5M": dict(
        size=13,
        k=35,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_13x13_k35_1.ckpt",
        model_sha="60d0c1640eeb803236da81385b9ccdb04070c06aa05cf5d6fb7c5f100843bc33",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([877937, 999983]),
            amps=jnp.array([1, 1.12]),
            mul_amp=0.000001,
            phases=jnp.asarray([0, 50000]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_60d0c_knots,
        opponent_config=dict(num_simulations=4),
    ),
    "13x13-k35-E5M": dict(
        size=13,
        k=35,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_13x13_k35_1.ckpt",
        model_sha="60d0c1640eeb803236da81385b9ccdb04070c06aa05cf5d6fb7c5f100843bc33",
        skill_sched_class=HarmonicSkillScheduler,
        skill_sched_kwargs=dict(
            periods=jnp.array([877937, 999983]),
            amps=jnp.array([1.25, 1.3]),
            mul_amp=0.00000055,
            phases=jnp.asarray([0, 25000]),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_60d0c_knots,
        opponent_config=dict(num_simulations=4),
    ),
    "13x13-k35-F5M": dict(
        size=13,
        k=35,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_13x13_k35_1.ckpt",
        model_sha="60d0c1640eeb803236da81385b9ccdb04070c06aa05cf5d6fb7c5f100843bc33",
        skill_sched_class=InterpolatedSkillScheduler,
        skill_sched_kwargs=dict(
            xs=jnp.asarray(
                [
                    0,
                    5e5,
                    7.5e5,
                    1e6,
                    1.3e6,
                    1.6e6,
                    1.8e6,
                    2e6,
                    2.3e6,
                    2.7e6,
                    3e6,
                    3.5e6,
                    4e6,
                    4.5e6,
                    5e6,
                ]
            ),
            ys=jnp.asarray(
                [0, 0.1, 0.3, 0.2, 0.75, 0, 0.25, 0.3, 0, 1, 1, 0.25, 0, 0.7, 1]
            ),
        ),
        skill_control_class=TemperatureSkillControl,
        skill_control_kwargs=model_60d0c_knots,
        opponent_config=dict(num_simulations=4),
    ),
    "19x19-k100-D5M": dict(
        size=19,
        k=100,
        opponent_path="https://huggingface.co/mikelma/continual-go/resolve/main/az_19x19_k100_1.ckpt",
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
