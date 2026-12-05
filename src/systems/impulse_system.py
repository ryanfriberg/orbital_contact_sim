from dataclasses import dataclass
import numpy as np
from physics_engine import PhysicsState, PhysicsStepResult, PhysicsSystem


@dataclass
class Maneuver:
    t_start: float       # sim time when burn begins (s)
    delta_v: np.ndarray  # 3-vector, inertial frame (m/s)
    target:  str = "b"    # "a" or "b"
    label:   str = ""


class ImpulseSystem(PhysicsSystem):
    """
    applies scheduled impulsive burns at specific simulatoin times
    just a velocity bump

    very simple system intended to demonstrate how a PhysicsEngine may scale in
    complexity with more PhysicsSystems
    """
    maneuvers: list[Maneuver] = []

    def __init__(self, maneuvers: list[Maneuver]):
        self.maneuvers = list(maneuvers)

    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        t0, t1 = state.t, state.t + dt
        a = state.a.copy()
        b = state.b.copy()
        fired: list[str] = []

        for m in self.maneuvers:
            # apply each maneuver
            if t0 <= m.t_start < t1:
                if m.target == "a":
                    a[3:] += m.delta_v
                else:
                    b[3:] += m.delta_v
                fired.append(m.label or f"{m.target}@{m.t_start:.1f}s")

        return PhysicsStepResult(
            state=PhysicsState(
                t=state.t, 
                a=a, 
                b=b,
                contact_radius_m=state.contact_radius_m
            ),
            steps_taken=0,
            events=[],
            metadata={"maneuvers_fired": fired} if fired else {},
        )