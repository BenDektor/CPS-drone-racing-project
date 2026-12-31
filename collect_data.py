import jax.numpy as jnp
import numpy as np

from acro_step_runtime import step, DEFAULT_STATE

DT = 0.01
VOLTAGES = [22.1, 22.5, 23.0, 23.5, 24.0]


def create_sine_wave(axis, t, A=0.3, f=2.0):
    """Excite one rate axis (0=roll, 1=pitch, 2=yaw), thrust off."""
    u = jnp.zeros((len(t), 4))
    u = u.at[:, axis].set(A * jnp.sin(2 * jnp.pi * f * t))
    u = u.at[:, 3].set(-1.0)
    return u


def rollout(actions, x0=DEFAULT_STATE):
    states = [x0]
    for u in actions:
        states.append(step(states[-1], u))
    return np.stack(states)  # (N+1, 21)


if __name__ == "__main__":
    rate_data = {}
    thrust_data = {}

    # (A) rate delays: 9 runs of 3 s
    t = jnp.arange(0, 3.0, DT)
    for axis in range(3):
        for f in [0.5, 2.0, 5.0]:
            name = f"axis{axis}_f{f}"
            actions = create_sine_wave(axis, t, f=f)
            
            rate_data[f"{name}_x"] = rollout(actions, DEFAULT_STATE)
            rate_data[f"{name}_u"] = np.asarray(actions)

    # (B) thrust steps: 110 runs of 0.3 s
    i = 0
    for V in VOLTAGES:
        for level in np.linspace(-1.0, 1.0, 11):
            for prev in [-1.0, float(level)]:
                x0 = (DEFAULT_STATE
                      .at[2].set(10.0)
                      .at[19].set(prev)
                      .at[20].set(V))
                name = f"step{i}"

                actions = jnp.zeros((30, 4)).at[:, 3].set(level)

                thrust_data[f"{name}_x"] = rollout(actions, x0)
                thrust_data[f"{name}_u"] = np.asarray(actions)
                i += 1

    np.savez("rate_data.npz", **rate_data)
    np.savez("thrust_data.npz", **thrust_data)