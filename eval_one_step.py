import jax
import matplotlib.pyplot as plt
import numpy as np

from model import step, DEFAULT_PARAMS
from fit_rate_thrust import load_runs, build_thrust_design

DT = 0.01

rate_runs = load_runs("rate_data.npz")
step_runs = load_runs("thrust_data.npz")

# same test split as in the fitting script
rate_test = [r for r in rate_runs if "_f2.0" in r[0]]
idx = np.random.default_rng(42).permutation(len(step_runs))
step_test = [step_runs[i] for i in idx[int(0.8 * len(idx)):]]

f = jax.jit(jax.vmap(lambda x, u: step(x, u, DT, DEFAULT_PARAMS)))

# one-step errors 
for label, runs in [("rate test", rate_test), ("thrust test", step_test)]:
    # predict each next state from the TRUE current state
    err = np.concatenate([np.asarray(f(x[:-1], u)) - x[1:] for _, x, u in runs])
    print(label)
    for name, s in [("p", slice(0, 3)), ("v", slice(3, 6)),
                    ("q", slice(9, 13)), ("omega", slice(13, 16))]:
        print(f"  {name:5s} MSE = {np.mean(err[:, s] ** 2):.3e}")

# roll / pitch / yaw response 
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for axis, (ax, label) in enumerate(zip(axes, ["roll", "pitch", "yaw"])):
    x, u = next((x, u) for name, x, u in rate_test if name.startswith(f"axis{axis}_"))
    pred = np.asarray(f(x[:-1], u))
    t = np.arange(1, len(x)) * DT
    ax.plot(t, x[1:, 13 + axis], label="measured")
    ax.plot(t, pred[:, 13 + axis], "--", label="predicted")
    ax.set_ylabel(f"{label} rate (rad/s)")
    ax.legend(loc="upper right")
axes[0].set_title("One-step rate prediction (test runs, 2 Hz sine)")
axes[-1].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig("rate_response.png", dpi=150)

# thrust fit at different voltages 
Phi, T, V = build_thrust_design(step_test)
u_applied = Phi[:, 1]
c = np.asarray(DEFAULT_PARAMS.thrust_coeffs, dtype=np.float64)
u_grid = np.linspace(-1.0, 1.0, 200)

voltages = [22.1, 22.5, 23.0, 23.5, 24.0]
fig, axes = plt.subplots(1, len(voltages), figsize=(16, 3.5), sharey=True)
for ax, v in zip(axes, voltages):
    mask = np.abs(V - v) < 0.2
    curve = (c[0] + c[1] * u_grid + c[2] * u_grid**2 + c[3] * u_grid**3
             + c[4] * v + c[5] * u_grid * v)
    ax.scatter(u_applied[mask], T[mask], s=10, label="measured")
    ax.plot(u_grid, curve, color="tab:orange", label="model")
    rmse = np.sqrt(np.mean((Phi[mask] @ c - T[mask]) ** 2)) if mask.any() else np.nan
    ax.set_title(f"{v} V (RMSE {rmse:.3f} N)")
    ax.set_xlabel("applied throttle")
axes[0].set_ylabel("thrust (N)")
axes[0].legend()
fig.tight_layout()
fig.savefig("thrust_fit.png", dpi=150)

print("Saved: rate_response.png, thrust_fit.png")