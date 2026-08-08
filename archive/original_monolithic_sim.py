"""
Single-axis reaction wheel attitude control simulation
=======================================================

Models a platform on a low-friction bearing with one reaction wheel,
including motor torque limits, wheel speed saturation, bearing friction,
sensor noise, a discrete-time controller, and a complementary filter.

Run:  python reaction_wheel_sim.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ----------------------------------------------------------------------
# 1. PLANT PARAMETERS  -- measure these on your real rig, don't guess
# ----------------------------------------------------------------------
@dataclass
class Plant:
    J_b: float = 0.05        # platform inertia about spin axis, EXCLUDING wheel [kg m^2]
    J_w: float = 8.0e-5      # wheel inertia [kg m^2]  (100 g alu disc, r = 40 mm)
    tau_max: float = 0.02    # peak motor torque [N m]
    w_max: float = 628.0     # wheel speed limit [rad/s]  (~6000 rpm)
    b_visc: float = 1.0e-4   # viscous bearing friction [N m s/rad]
    tau_coul: float = 3.0e-4 # Coulomb bearing friction [N m]
    tau_dist: float = 0.0    # constant external disturbance torque [N m]


@dataclass
class Sensors:
    gyro_noise: float = 2.0e-3    # rad/s, 1-sigma
    gyro_bias: float = 1.0e-2     # rad/s, constant bias
    ang_noise: float = np.deg2rad(0.5)  # absolute angle sensor, 1-sigma
    ang_rate_hz: float = 20.0     # absolute sensor update rate


# ----------------------------------------------------------------------
# 2. CONTINUOUS DYNAMICS
#
#    System momentum about the axis:  H = J_b*w + J_w*w_w
#    Motor applies +tau to the wheel, -tau to the platform (Newton's 3rd).
#
#       J_b * dw/dt   = -tau + tau_friction + tau_dist
#       J_w * dw_w/dt = +tau
#
#    where w   = platform rate in the inertial frame
#          w_w = wheel rate in the inertial frame
#    An encoder on the motor measures the RELATIVE rate (w_w - w).
# ----------------------------------------------------------------------
def derivatives(state, tau, p: Plant):
    theta, w, w_w = state

    # Bearing friction always opposes platform motion
    tau_f = -p.b_visc * w - p.tau_coul * np.tanh(w / 1e-3)

    dw = (-tau + tau_f + p.tau_dist) / p.J_b
    dw_w = tau / p.J_w
    return np.array([w, dw, dw_w])


def apply_limits(tau_cmd, w_w, p: Plant):
    """Torque saturation, plus wheel speed saturation (can't spin up further)."""
    tau = np.clip(tau_cmd, -p.tau_max, p.tau_max)
    if w_w >= p.w_max and tau > 0:
        tau = 0.0
    if w_w <= -p.w_max and tau < 0:
        tau = 0.0
    return tau


# ----------------------------------------------------------------------
# 3. ESTIMATOR: complementary filter
#    Gyro is smooth but drifts. Absolute sensor is noisy but bounded.
#    Integrate the gyro fast, nudge towards the absolute sensor slowly.
# ----------------------------------------------------------------------
class ComplementaryFilter:
    def __init__(self, tau_c=1.0):
        self.theta = 0.0
        self.w = 0.0
        self.tau_c = tau_c   # crossover time constant [s]

    def predict(self, gyro, dt):
        self.w = gyro
        self.theta += gyro * dt

    def correct(self, theta_meas, dt_meas):
        k = dt_meas / (self.tau_c + dt_meas)
        self.theta += k * (theta_meas - self.theta)


# ----------------------------------------------------------------------
# 4. CONTROLLER: PD on angle error
#
#    Desired torque ON THE PLATFORM:  tau_p = Kp*e + Kd*de
#    Motor torque is the negative of that (reaction).
#
#    Closed loop (ignoring friction):  J_b*e'' + Kd*e' + Kp*e = 0
#       => wn   = sqrt(Kp / J_b)
#          zeta = Kd / (2*sqrt(Kp*J_b))
#    So pick wn and zeta, then back out the gains. Never tune blind.
# ----------------------------------------------------------------------
def pd_gains(J_b, wn, zeta):
    Kp = J_b * wn**2
    Kd = 2.0 * zeta * np.sqrt(Kp * J_b)
    return Kp, Kd


def rate_limited_ref(theta_cmd, ref_prev, max_rate, dt):
    """Ramp the setpoint instead of stepping it -- keeps you out of saturation."""
    step = np.clip(theta_cmd - ref_prev, -max_rate * dt, max_rate * dt)
    return ref_prev + step


# ----------------------------------------------------------------------
# 5. SIMULATION LOOP
# ----------------------------------------------------------------------
def simulate(theta_cmd=np.deg2rad(90), t_end=25.0, dt=5e-4, ctrl_hz=200.0,
             wn=0.5, zeta=0.8, use_ref_ramp=True, max_slew_rate=0.35,
             p=None, s=None, seed=0):

    p = p or Plant()
    s = s or Sensors()
    rng = np.random.default_rng(seed)

    Kp, Kd = pd_gains(p.J_b, wn, zeta)

    state = np.array([0.0, 0.0, 0.0])   # theta, w, w_w
    est = ComplementaryFilter(tau_c=1.0)
    ref = 0.0
    tau = 0.0

    n = int(t_end / dt)
    ctrl_every = int(round((1.0 / ctrl_hz) / dt))
    ang_every = int(round((1.0 / s.ang_rate_hz) / dt))

    log = {k: np.zeros(n) for k in
           ["t", "theta", "theta_est", "ref", "w", "w_w", "tau", "h_total"]}

    for i in range(n):
        t = i * dt

        # --- sensors ---
        gyro = state[1] + s.gyro_bias + rng.normal(0, s.gyro_noise)
        est.predict(gyro, dt)
        if i % ang_every == 0:
            theta_meas = state[0] + rng.normal(0, s.ang_noise)
            est.correct(theta_meas, ang_every * dt)

        # --- controller (runs at ctrl_hz, not every sim step) ---
        if i % ctrl_every == 0:
            dt_c = ctrl_every * dt
            ref = rate_limited_ref(theta_cmd, ref, max_slew_rate, dt_c) \
                  if use_ref_ramp else theta_cmd
            e = ref - est.theta
            de = -est.w                      # d(ref)/dt ~ 0 between ramp steps
            tau_platform = Kp * e + Kd * de
            tau = apply_limits(-tau_platform, state[2], p)

        # --- integrate plant (RK4) ---
        k1 = derivatives(state, tau, p)
        k2 = derivatives(state + 0.5 * dt * k1, tau, p)
        k3 = derivatives(state + 0.5 * dt * k2, tau, p)
        k4 = derivatives(state + dt * k3, tau, p)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        for k, v in zip(["t", "theta", "theta_est", "ref", "w", "w_w", "tau"],
                        [t, state[0], est.theta, ref, state[1], state[2], tau]):
            log[k][i] = v
        log["h_total"][i] = p.J_b * state[1] + p.J_w * state[2]

    return log, p


# ----------------------------------------------------------------------
# 6. PLOTS
# ----------------------------------------------------------------------
def plot(log, p, fname="reaction_wheel_sim.png"):
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)

    ax[0].plot(log["t"], np.rad2deg(log["ref"]), "k--", lw=1, label="reference")
    ax[0].plot(log["t"], np.rad2deg(log["theta"]), label="true")
    ax[0].plot(log["t"], np.rad2deg(log["theta_est"]), ":", label="estimated")
    ax[0].set_ylabel("angle [deg]"); ax[0].legend(); ax[0].grid(alpha=.3)

    ax[1].plot(log["t"], np.rad2deg(log["w"]))
    ax[1].set_ylabel("platform rate [deg/s]"); ax[1].grid(alpha=.3)

    ax[2].plot(log["t"], log["w_w"] * 60 / (2 * np.pi))
    ax[2].axhline(p.w_max * 60 / (2 * np.pi), color="r", ls="--", lw=1)
    ax[2].axhline(-p.w_max * 60 / (2 * np.pi), color="r", ls="--", lw=1)
    ax[2].set_ylabel("wheel speed [rpm]"); ax[2].grid(alpha=.3)

    ax[3].plot(log["t"], log["tau"] * 1e3)
    ax[3].axhline(p.tau_max * 1e3, color="r", ls="--", lw=1)
    ax[3].axhline(-p.tau_max * 1e3, color="r", ls="--", lw=1)
    ax[3].set_ylabel("motor torque [mN m]"); ax[3].set_xlabel("time [s]")
    ax[3].grid(alpha=.3)

    fig.suptitle("Single-axis reaction wheel: 90 deg slew", y=0.995)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    return fname


if __name__ == "__main__":
    log, p = simulate()

    settle = np.rad2deg(log["theta"][-1])
    peak_rpm = np.max(np.abs(log["w_w"])) * 60 / (2 * np.pi)
    print(f"final angle      : {settle:.2f} deg")
    print(f"peak wheel speed : {peak_rpm:.0f} rpm  (limit {p.w_max*60/(2*np.pi):.0f})")
    print(f"momentum drift   : {log['h_total'][-1] - log['h_total'][0]:+.2e} kg m^2/s"
          "   <- should be small; nonzero only from friction")

    print("saved:", plot(log, p))