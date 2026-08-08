"""
dynamics.py -- rigid-body plant model and the integrator.

System momentum about the axis:  H = J_b*w + J_w*w_w
The motor applies +tau to the wheel and -tau to the platform (Newton's third law):

    J_b * dw/dt   = -tau + tau_friction + tau_dist
    J_w * dw_w/dt = +tau

w   = platform rate in the inertial frame
w_w = wheel rate in the inertial frame
A motor encoder measures the RELATIVE rate (w_w - w), not w_w.
"""

import numpy as np

from .config import PlantParams

# State vector layout. Wheel angle is carried only so the UI can draw a spoke.
IDX_THETA = 0    # platform angle [rad]
IDX_W = 1        # platform rate [rad/s]
IDX_THETA_W = 2  # wheel angle [rad]
IDX_W_W = 3      # wheel rate [rad/s]
STATE_SIZE = 4

# Width of the tanh used to smooth the Coulomb friction sign function [rad/s].
_COULOMB_SMOOTHING = 1e-3


def initial_state() -> np.ndarray:
    return np.zeros(STATE_SIZE)


def bearing_friction(w: float, plant: PlantParams) -> float:
    """Viscous + (smoothed) Coulomb friction, always opposing platform motion."""
    return -plant.b_visc * w - plant.tau_coul * np.tanh(w / _COULOMB_SMOOTHING)


def state_derivative(state: np.ndarray, tau: float, plant: PlantParams) -> np.ndarray:
    """Continuous-time derivative of the state vector."""
    w = state[IDX_W]
    w_w = state[IDX_W_W]

    tau_f = bearing_friction(w, plant)
    dw = (-tau + tau_f + plant.tau_dist) / plant.J_b
    dw_w = tau / plant.J_w

    return np.array([w, dw, w_w, dw_w])


def saturate_torque(tau_cmd: float, w_w: float, plant: PlantParams) -> float:
    """Motor torque limit, plus wheel-speed saturation (cannot spin up further)."""
    tau = float(np.clip(tau_cmd, -plant.tau_max, plant.tau_max))
    if w_w >= plant.w_max and tau > 0.0:
        tau = 0.0
    if w_w <= -plant.w_max and tau < 0.0:
        tau = 0.0
    return tau


def rk4_step(state: np.ndarray, tau: float, plant: PlantParams, dt: float) -> np.ndarray:
    """One classic Runge-Kutta 4 step with zero-order-hold torque."""
    k1 = state_derivative(state, tau, plant)
    k2 = state_derivative(state + 0.5 * dt * k1, tau, plant)
    k3 = state_derivative(state + 0.5 * dt * k2, tau, plant)
    k4 = state_derivative(state + dt * k3, tau, plant)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def total_momentum(state: np.ndarray, plant: PlantParams) -> float:
    """Angular momentum of the whole assembly [kg m^2/s]. Drifts only via friction."""
    return plant.J_b * state[IDX_W] + plant.J_w * state[IDX_W_W]
