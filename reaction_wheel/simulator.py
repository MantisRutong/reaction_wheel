"""
simulator.py -- glues plant, sensors, estimator and controller together.

Two ways to use it:

    sim = ReactionWheelSimulator()
    log = sim.run_batch(t_end=25.0)          # headless, returns arrays

    sim = ReactionWheelSimulator()
    sim.set_target_deg(90)
    sim.advance(0.02)                        # step forward in real time
    frame = sim.snapshot()                   # current state for drawing
"""

from collections import deque

import numpy as np

from . import dynamics
from .config import SimulationConfig
from .controller import PDAttitudeController
from .estimator import ComplementaryFilter, SensorModel

TELEMETRY_CHANNELS = ("t", "theta", "theta_est", "reference",
                      "w", "w_wheel", "tau", "momentum")


class ReactionWheelSimulator:
    """Fixed-step simulation of a single-axis reaction wheel platform."""

    def __init__(self, config: SimulationConfig = None):
        self.config = config or SimulationConfig()
        self.plant = self.config.plant
        self.sensors_params = self.config.sensors
        self.integration = self.config.integration

        self.controller = PDAttitudeController(self.config.controller, self.plant)
        self.estimator = ComplementaryFilter(self.config.controller.filter_tau)
        self.reset()

    # -- lifecycle -----------------------------------------------------
    def reset(self, keep_target: bool = True) -> None:
        target = self.controller.target if keep_target else 0.0
        rng = np.random.default_rng(self.integration.seed)

        self.sensors = SensorModel(self.sensors_params, rng)
        self.state = dynamics.initial_state()
        self.estimator.reset()
        self.controller.reset()
        self.controller.set_target(target)

        self.tau = 0.0
        self.t = 0.0
        self.step_index = 0

        maxlen = int(self.integration.history_seconds / self.integration.dt)
        self.history = {ch: deque(maxlen=maxlen) for ch in TELEMETRY_CHANNELS}
        self._record()

    def set_target_deg(self, degrees: float) -> None:
        self.controller.set_target_deg(degrees)

    # -- stepping ------------------------------------------------------
    @property
    def _control_period_steps(self) -> int:
        return max(1, int(round((1.0 / self.config.controller.rate_hz)
                                / self.integration.dt)))

    @property
    def _angle_sensor_period_steps(self) -> int:
        return max(1, int(round((1.0 / self.sensors_params.ang_rate_hz)
                                / self.integration.dt)))

    def step(self) -> None:
        """Advance exactly one integration step."""
        dt = self.integration.dt
        i = self.step_index

        # --- sensors + estimator ---
        gyro = self.sensors.read_gyro(self.state[dynamics.IDX_W])
        self.estimator.predict(gyro, dt)

        ang_every = self._angle_sensor_period_steps
        if i % ang_every == 0:
            theta_meas = self.sensors.read_angle(self.state[dynamics.IDX_THETA])
            self.estimator.correct(theta_meas, ang_every * dt)

        # --- controller (runs at its own rate, not every sim step) ---
        ctrl_every = self._control_period_steps
        if i % ctrl_every == 0:
            tau_cmd = self.controller.update(
                self.estimator.theta, self.estimator.w, ctrl_every * dt)
            self.tau = dynamics.saturate_torque(
                tau_cmd, self.state[dynamics.IDX_W_W], self.plant)

        # --- plant ---
        self.state = dynamics.rk4_step(self.state, self.tau, self.plant, dt)
        self.t += dt
        self.step_index += 1
        self._record()

    def advance(self, duration: float) -> None:
        """Advance by roughly `duration` seconds of simulated time."""
        for _ in range(max(1, int(round(duration / self.integration.dt)))):
            self.step()

    # -- outputs -------------------------------------------------------
    def _record(self) -> None:
        s = self.state
        values = {
            "t": self.t,
            "theta": s[dynamics.IDX_THETA],
            "theta_est": self.estimator.theta,
            "reference": self.controller.reference,
            "w": s[dynamics.IDX_W],
            "w_wheel": s[dynamics.IDX_W_W],
            "tau": self.tau,
            "momentum": dynamics.total_momentum(s, self.plant),
        }
        for channel, value in values.items():
            self.history[channel].append(value)

    def snapshot(self) -> dict:
        """Scalar view of the current instant, in display units."""
        s = self.state
        return {
            "t": self.t,
            "theta_deg": np.rad2deg(s[dynamics.IDX_THETA]),
            "theta_est_deg": np.rad2deg(self.estimator.theta),
            "reference_deg": np.rad2deg(self.controller.reference),
            "target_deg": np.rad2deg(self.controller.target),
            "error_deg": np.rad2deg(self.controller.target - s[dynamics.IDX_THETA]),
            "wheel_angle_rad": s[dynamics.IDX_THETA_W],
            "wheel_rpm": s[dynamics.IDX_W_W] * 60.0 / (2.0 * np.pi),
            "platform_rate_dps": np.rad2deg(s[dynamics.IDX_W]),
            "tau_mNm": self.tau * 1e3,
            "saturated": abs(self.tau) >= self.plant.tau_max * 0.999,
            "wheel_saturated": abs(s[dynamics.IDX_W_W]) >= self.plant.w_max * 0.999,
        }

    def telemetry(self) -> dict:
        """History as numpy arrays, ready for plotting."""
        return {ch: np.asarray(buf) for ch, buf in self.history.items()}

    def run_batch(self, t_end: float = 25.0, target_deg: float = 90.0) -> dict:
        """Headless run from t=0. Returns the full telemetry log."""
        self.integration.history_seconds = t_end + self.integration.dt
        self.reset(keep_target=False)
        self.set_target_deg(target_deg)
        self.advance(t_end)
        return self.telemetry()
