"""
config.py -- all tunable parameters in one place.

Nothing in here does any work. If you change the rig, change these numbers
and nothing else. Measure them; do not guess.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class PlantParams:
    """Physical properties of the platform + wheel + bearing."""

    J_b: float = 0.05          # platform inertia about spin axis, EXCLUDING wheel [kg m^2]
    J_w: float = 8.0e-5        # wheel inertia [kg m^2] (100 g aluminium disc, r = 40 mm)
    tau_max: float = 0.02      # peak motor torque [N m]
    w_max: float = 628.0       # wheel speed limit [rad/s] (~6000 rpm)
    b_visc: float = 1.0e-4     # viscous bearing friction [N m s/rad]
    tau_coul: float = 3.0e-4   # Coulomb bearing friction [N m]
    tau_dist: float = 0.0      # constant external disturbance torque [N m]

    @property
    def w_max_rpm(self) -> float:
        return self.w_max * 60.0 / (2.0 * np.pi)


@dataclass
class SensorParams:
    """Noise and update-rate model for the sensors."""

    gyro_noise: float = 2.0e-3                # rad/s, 1-sigma
    gyro_bias: float = 1.0e-2                 # rad/s, constant bias
    ang_noise: float = np.deg2rad(0.5)        # absolute angle sensor, 1-sigma
    ang_rate_hz: float = 20.0                 # absolute sensor update rate [Hz]


@dataclass
class ControllerParams:
    """Closed-loop shape, specified physically rather than as raw gains."""

    wn: float = 0.5             # natural frequency [rad/s]
    zeta: float = 0.8           # damping ratio [-]
    rate_hz: float = 200.0      # discrete controller update rate [Hz]
    use_ref_ramp: bool = True   # ramp the setpoint instead of stepping it
    max_slew_rate: float = 0.35  # reference slew limit [rad/s]
    filter_tau: float = 1.0     # complementary filter crossover time constant [s]


@dataclass
class SimParams:
    """Integration settings."""

    dt: float = 5.0e-4          # integration step [s]
    seed: int = 0               # RNG seed for sensor noise
    history_seconds: float = 30.0  # how much telemetry the live view keeps


@dataclass
class SimulationConfig:
    """Bundle passed around by the simulator and the UI."""

    plant: PlantParams = None
    sensors: SensorParams = None
    controller: ControllerParams = None
    integration: SimParams = None

    def __post_init__(self):
        self.plant = self.plant or PlantParams()
        self.sensors = self.sensors or SensorParams()
        self.controller = self.controller or ControllerParams()
        self.integration = self.integration or SimParams()
