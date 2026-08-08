"""
reaction_wheel -- single-axis reaction wheel attitude control simulation.

Modules
-------
config      : all tunable parameters (plant, sensors, controller, integration)
dynamics    : rigid-body equations of motion, saturation, RK4 integrator
estimator   : sensor noise model + complementary filter
controller  : PD attitude controller with a rate-limited reference
simulator   : ties everything together, steps the sim, logs telemetry
live_view   : interactive real-time UI (animation + scrolling plots + sliders)
plots       : static plots and a text summary of a finished run
"""

from .config import (ControllerParams, PlantParams, SensorParams,
                     SimParams, SimulationConfig)
from .controller import PDAttitudeController, pd_gains
from .estimator import ComplementaryFilter, SensorModel
from .simulator import ReactionWheelSimulator

__all__ = [
    "ControllerParams", "PlantParams", "SensorParams", "SimParams",
    "SimulationConfig", "PDAttitudeController", "pd_gains",
    "ComplementaryFilter", "SensorModel", "ReactionWheelSimulator",
]
__version__ = "1.0.0"
