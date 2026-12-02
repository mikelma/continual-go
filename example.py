import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from src.continual_go import plot_board, get_benchmark


def act_randomly(key, mask):
    """Ignore observation and choose randomly from legal actions"""
    mask = mask.reshape(-1)
    probs = mask / mask.sum()
    logits = jnp.maximum(jnp.log(probs), jnp.finfo(probs.dtype).min)
    return jax.random.categorical(key, logits=logits, axis=-1)


key = jax.random.key(42)

env = get_benchmark("9x9-k16-D2M")
# env = get_benchmark("19x19-k100-D5M")

state = env.init()  # get the initial state (deterministic)

step_fn = jax.jit(env.step)

while True:  # wow! this is truly continual!
    plt.cla()
    plot_board(state.board, ax=plt.gca(), show=False)
    plt.pause(0.1)

    key, key_act, key_step = jax.random.split(key, num=3)

    action = act_randomly(key_act, env.legal_actions(state))

    state, reward = step_fn(key_step, state, action)

    print(reward)
