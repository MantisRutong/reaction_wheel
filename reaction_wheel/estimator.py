"""
estimator.py -- attitude estimation from noisy sensors.

The gyro is smooth but drifts. The absolute angle sensor is noisy but bounded.
Integrate the gyro fast, then nudge the result towards the absolute sensor slowly.
That is all a complementary filter is.
"""

from .config import SensorParams


class ComplementaryFilter:
    """First-order complementary filter on angle."""

    def __init__(self, crossover_tau: float = 1.0):
        self.crossover_tau = crossover_tau  # crossover time constant [s]
        self.theta = 0.0
        self.w = 0.0

    def reset(self) -> None:
        self.theta = 0.0
        self.w = 0.0

    def predict(self, gyro_rate: float, dt: float) -> None:
        """High-rate step: trust the gyro."""
        self.w = gyro_rate
        self.theta += gyro_rate * dt

    def correct(self, theta_measured: float, dt_measurement: float) -> None:
        """Low-rate step: pull towards the absolute sensor."""
        k = dt_measurement / (self.crossover_tau + dt_measurement)
        self.theta += k * (theta_measured - self.theta)


class SensorModel:
    """Turns the true state into the corrupted measurements the controller sees."""

    def __init__(self, params: SensorParams, rng):
        self.params = params
        self.rng = rng

    def read_gyro(self, true_rate: float) -> float:
        p = self.params
        return true_rate + p.gyro_bias + self.rng.normal(0.0, p.gyro_noise)

    def read_angle(self, true_angle: float) -> float:
        return true_angle + self.rng.normal(0.0, self.params.ang_noise)
