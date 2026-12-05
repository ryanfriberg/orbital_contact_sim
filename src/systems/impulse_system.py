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
        pass