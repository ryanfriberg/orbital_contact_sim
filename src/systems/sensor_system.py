from dataclasses import dataclass, field
import numpy as np

from physics_engine import PhysicsState, PhysicsStepResult, PhysicsSystem


@dataclass(frozen=True)
class ProximityReading:
    t: float
    range_m: float
    range_rate_mps: float
    in_threshold: bool # range < threshold_m
    in_range: bool     # range < max_range_m


@dataclass
class ProximitySensor:
    max_range_m: float = 200.0
    threshold_m: float = 20.0
    sample_interval_s: float = 0.5

    _last: ProximityReading | None = None
    _last_t: float = -1e9

    def sample(self, state: PhysicsState) -> ProximityReading:
        if (self._last is not None
                and state.t - self._last_t < self.sample_interval_s):
            return self._last

        rel   = state.b[:3] - state.a[:3]
        dist  = float(np.linalg.norm(rel))
        n_hat = rel / dist if dist > 1e-12 else np.array([1.0, 0.0, 0.0])
        rate  = float(np.dot(state.b[3:] - state.a[3:], n_hat))

        reading = ProximityReading(
            t=state.t,
            range_m=dist,
            range_rate_mps=rate,
            in_threshold=(dist < self.threshold_m),
            in_range=(dist < self.max_range_m),
        )
        self._last, self._last_t = reading, state.t
        return reading


class SensorSystem(PhysicsSystem):
    # runs the sensor and writes its reading into state.metadata[key]
    def __init__(self, sensor: ProximitySensor, key: str = "proximity"):
        self.sensor = sensor
        self.key = key

    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        reading = self.sensor.sample(state)
        new_state = state.copy()
        new_state.metadata[self.key] = reading
        return PhysicsStepResult(
            state=new_state,
            steps_taken=0,
            metadata={self.key: reading},
        )