import jax
import jax.numpy as jnp
import numpy as np
import optax

from model import DEFAULT_PARAMS as params

DT = 0.01

RATE_DATA_PATH = "rate_data.npz"
THRUST_DATA_PATH = "thrust_data.npz"
OUT_PATH = "task1_params.npz"


def load_runs(path: str):
    raw = np.load(path)
    names = sorted(k[:-2] for k in raw.files if k.endswith("_x"))
    return [
        (name, raw[f"{name}_x"].astype(np.float32), raw[f"{name}_u"].astype(np.float32))
        for name in names
    ]


def lag_alpha(dt: float, tau):
    return 1.0 - jnp.exp(-dt / tau)


def rate_run_mse(log_tau_rates, x, u):
    tau_rates = jnp.exp(log_tau_rates)
    alpha = lag_alpha(DT, tau_rates)
    u_prev = x[:-1, 16:19]
    u_cmd = u[:, :3]
    u_delay = u_prev + alpha * (u_cmd - u_prev)
    omega_pred = jnp.deg2rad(u_delay * params.max_rate)
    omega_meas = x[1:, 13:16]
    return jnp.mean((omega_pred - omega_meas) ** 2)


def fit_rate_tau(train_runs, test_runs, steps: int = 3000, lr: float = 1e-2):
    
    # initial guess (0.05s) for tau, with log bc time-constant cannot be negative or zero
    log_tau = jnp.log(jnp.array([0.05, 0.05, 0.05], dtype=jnp.float32))
    
    opt = optax.adam(lr)
    opt_state = opt.init(log_tau)

    def mean_loss(lt, runs):
        return jnp.mean(jnp.stack([rate_run_mse(lt, x, u) for _, x, u in runs]))

    @jax.jit
    def update(lt, state):
        loss, grads = jax.value_and_grad(mean_loss)(lt, train_runs)
        updates, new_state = opt.update(grads, state, lt)
        return optax.apply_updates(lt, updates), new_state, loss

    for s in range(steps):
        log_tau, opt_state, loss = update(log_tau, opt_state)
        if (s + 1) % 500 == 0 or s == 0:
            test_mse = float(mean_loss(log_tau, test_runs))
            print(f"[rate {s + 1:4d}] train_mse={float(loss):.6e} test_mse={test_mse:.6e}")

    tau_rates = np.asarray(jnp.exp(log_tau), dtype=np.float32)
    test_mse = float(mean_loss(log_tau, test_runs))
    return tau_rates, test_mse


def fit_tau3(runs):
    d = np.concatenate([u[:, 3] - x[:-1, 19] for _, x, u in runs]).astype(np.float64)
    r = np.concatenate([x[1:, 19] - x[:-1, 19] for _, x, u in runs]).astype(np.float64)
    alpha = np.clip(d @ r / (d @ d), 1e-6, 1 - 1e-6)
    return float(-DT / np.log1p(-alpha))


def build_thrust_design(runs, max_speed: float = 1.5, min_cos_tilt: float = 0.98):
    phis, targets, voltages = [], [], []

    for _, x, u in runs:
        x = x.astype(np.float64)
        speed = np.linalg.norm(x[:-1, 3:6], axis=-1)
        V = x[:-1, 20]
        qx, qy = x[:-1, 10], x[:-1, 11]
        cos_tilt = 1.0 - 2.0 * (qx**2 + qy**2)

        mask = (speed < max_speed) & (cos_tilt > min_cos_tilt) & (V >= 22.0) & (V <= 24.0)

        u_m = x[1:, 19][mask]          # applied throttle
        V_m = V[mask]
        T = params.m * (x[1:, 8][mask] + params.g)

        phis.append(np.stack(
            [np.ones_like(u_m), u_m, u_m**2, u_m**3, V_m, u_m * V_m], axis=-1))
        targets.append(T)
        voltages.append(V_m)

    return np.concatenate(phis), np.concatenate(targets), np.concatenate(voltages)


def fit_thrust_and_tau3(train_runs, test_runs, ridge: float = 1e-3):
    tau3 = fit_tau3(train_runs)

    Phi_tr, T_tr, _ = build_thrust_design(train_runs)
    c = np.linalg.solve(Phi_tr.T @ Phi_tr + ridge * np.eye(6), Phi_tr.T @ T_tr)

    Phi_te, T_te, V_te = build_thrust_design(test_runs)
    err = Phi_te @ c - T_te
    test_mse = float(np.mean(err**2))

    print(f"[thrust] tau3={tau3:.4f}s, test_MSE={test_mse:.4f}, test_RMSE={np.sqrt(test_mse):.4f}")
    for v_target in [22.1, 22.5, 23.0, 23.5, 24.0]:
        mask = np.abs(V_te - v_target) < 0.2
        if np.any(mask):
            print(f"  V~{v_target:.1f}V: RMSE={np.sqrt(np.mean(err[mask]**2)):.4f}")

    return tau3, c.astype(np.float32), test_mse


def main():
    rate_runs = load_runs(RATE_DATA_PATH)
    step_runs = load_runs(THRUST_DATA_PATH)

    rate_train = [r for r in rate_runs if "_f2.0" not in r[0]]
    rate_test = [r for r in rate_runs if "_f2.0" in r[0]]

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(step_runs))
    cut = int(0.8 * len(idx))
    step_train = [step_runs[i] for i in idx[:cut]]
    step_test = [step_runs[i] for i in idx[cut:]]

    tau_rates, rate_test_mse = fit_rate_tau(rate_train, rate_test)
    tau3, thrust_coeffs, thrust_test_mse = fit_thrust_and_tau3(step_train, step_test)

    tau = np.concatenate([tau_rates, np.array([tau3], dtype=np.float32)])
    np.savez(
        OUT_PATH,
        tau=tau,
        thrust_coeffs=thrust_coeffs,
        rate_test_mse=np.array(rate_test_mse, dtype=np.float32),
        thrust_test_mse=np.array(thrust_test_mse, dtype=np.float32),
    )
    print("Saved:", OUT_PATH)
    print("tau:", tau)
    print("thrust_coeffs:", thrust_coeffs)


if __name__ == "__main__":
    main()