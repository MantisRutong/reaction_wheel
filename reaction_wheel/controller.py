"""
controller.py -- PD attitude controller with a rate-limited reference.

Desired torque ON THE PLATFORM:  tau_p = Kp*e + Kd*de
The motor torque is the negative of that (it is a reaction wheel).

Closed loop, ignoring friction:  J_b*e'' + Kd*e' + Kp*e = 0
    wn   = sqrt(Kp / J_b)
    zeta = Kd / (2*sqrt(Kp*J_b))

So pick wn and zeta, then back out the gains. Never tune blind.
"""

import numpy as np

from .config import ControllerParams, PlantParams


def pd_gains(J_b: float, wn: float, zeta: float):
    """Convert a desired closed-loop shape into (Kp, Kd)."""
    Kp = J_b * wn ** 2
    Kd = 2.0 * zeta * np.sqrt(Kp * J_b)
    return Kp, Kd


def rate_limited_reference(target: float, ref_prev: float,
                           max_rate: float, dt: float) -> float:
    """Ramp the setpoint instead of stepping it -- keeps you out of saturation."""
    step = np.clip(target - ref_prev, -max_rate * dt, max_rate * dt)
    return ref_prev + step


class PDAttitudeController:
    """Discrete PD controller. Owns the reference ramp and the gain schedule."""

    def __init__(self, params: ControllerParams, plant: PlantParams):
        self.params = params
        self.plant = plant
        self.target = 0.0    # commanded angle [rad]
        self.reference = 0.0  # ramped setpoint actually tracked [rad]
        self.Kp, self.Kd = pd_gains(plant.J_b, params.wn, params.zeta)

    # -- configuration -------------------------------------------------
    def retune(self, wn: float = None, zeta: float = None) -> None:
        if wn is not None:
            self.params.wn = wn
        if zeta is not None:
            self.params.zeta = zeta
        self.Kp, self.Kd = pd_gains(self.plant.J_b, self.params.wn, self.params.zeta)

    def set_target(self, target_rad: float) -> None:
        self.target = float(target_rad)

    def set_target_deg(self, target_deg: float) -> None:
        self.set_target(np.deg2rad(target_deg))

    def reset(self, reference: float = 0.0) -> None:
        self.reference = reference

    # -- runtime -------------------------------------------------------
    def update(self, theta_est: float, w_est: float, dt: float) -> float:
        """Return the MOTOR torque command [N m] for this control tick."""
        if self.params.use_ref_ramp:
            self.reference = rate_limited_reference(
                self.target, self.reference, self.params.max_slew_rate, dt)
        else:
            self.reference = self.target

        error = self.reference - theta_est
        error_rate = -w_est  # d(ref)/dt ~ 0 between ramp steps
        torque_on_platform = self.Kp * error + self.Kd * error_rate
        return -torque_on_platform
