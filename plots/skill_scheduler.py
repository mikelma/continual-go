from __future__ import annotations
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jax
import jax.numpy as jnp

from src.continual_go.skill_sched.linear import LinearSkillScheduler
from src.continual_go.skill_sched.harmonic import HarmonicSkillScheduler
from src.continual_go.skill_sched.interp import InterpolatedSkillScheduler
from src.continual_go.skill_sched.switching import SwitchingSkillScheduler
from src.continual_go.benchmarks import get_benchmark
import tyro
import matplotlib.pyplot as plt
from typing import Optional
from pathlib import Path

from plots.style import apply_style

import dataclasses


@dataclasses.dataclass
class Linear:
    value: float = 0
    delta: float = 0


@dataclasses.dataclass
class Harmonic:
    periods: tuple[float, ...] = (10.0, 50.0, 200.0)
    amps: tuple[float, ...] = (1.0,)
    mul_amp: float = 1
    phases: tuple[float, ...] = (0.0,)


@dataclasses.dataclass
class Interp:
    xs: tuple[float, ...] = (
        0,
        int(2e5),
        int(5e5),
        int(7e5),
        int(8e5),
        int(1e6),
    )
    ys: tuple[float, ...] = (0, 0.1, 0.3, 0.8, 0.2, 1)


@dataclasses.dataclass
class Switching:
    freq: int = 200_000


@dataclasses.dataclass
class Benchmark:
    name: str


@dataclasses.dataclass
class Args:
    method: Linear | Harmonic | Interp | Benchmark | Switching
    steps: int = 1_000_000
    seed: int = 42
    font_size: int = 22
    save: Optional[Path] = None


if __name__ == "__main__":
    args = tyro.cli(Args)
    key = jax.random.key(args.seed)

    clss = [
        (Linear, LinearSkillScheduler),
        (Harmonic, HarmonicSkillScheduler),
        (Interp, InterpolatedSkillScheduler),
        (Switching, SwitchingSkillScheduler),
        (Benchmark, None),
    ]
    scheduler = None
    for cls_arg, cls_sched in clss:
        if isinstance(args.method, cls_arg) and cls_sched is not None:
            cfg = dataclasses.asdict(args.method)

            for k, v in cfg.items():
                print(k, v)
                if isinstance(v, tuple):
                    cfg[k] = jnp.array(v)

            if "key" in cls_sched.__init__.__code__.co_varnames:
                cfg = dict(
                    {
                        "key": key,
                    },
                    **cfg,
                )
            scheduler = cls_sched(**cfg)
            break

        if isinstance(args.method, cls_arg) and cls_sched is None:
            env = get_benchmark(name=args.method.name)
            scheduler = env.init().skill_sched
            break

    def _body(sched, _val):
        value, new_sched = sched.get()
        return new_sched, value

    iters = jax.numpy.arange(args.steps)
    _carry, values = jax.lax.scan(_body, scheduler, iters)

    apply_style()

    plt.rcParams.update(
        {
            # "text.usetex": True,
            # "font.family": "TeX Gyre Termes",
            # "font.sans-serif": "TeX Gyre Termes",
            "font.size": args.font_size,
        }
    )
    plt.plot(values)
    plt.xlabel("Steps", fontsize=args.font_size)
    plt.ylabel("Skill level", fontsize=args.font_size)
    # plt.gca().spines[["right", "top"]].set_visible(False)
    plt.grid()
    plt.tight_layout()

    if args.save is not None:
        plt.savefig(args.save)

    plt.show()
