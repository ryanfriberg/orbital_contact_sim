import numpy as np
from physics_engine import PhysicsState
from utils import MU_EARTH


def energy_per_kg(state: PhysicsState, mu: float = MU_EARTH) -> float:
    # specific orbital energy summed over both craft (equal masses assumed)
    ra = float(np.linalg.norm(state.a[:3]))
    rb = float(np.linalg.norm(state.b[:3]))
    va2 = float(np.dot(state.a[3:], state.a[3:]))
    vb2 = float(np.dot(state.b[3:], state.b[3:]))
    return 0.5 * va2 - mu / ra + 0.5 * vb2 - mu / rb


def angular_momentum_per_kg(state: PhysicsState) -> np.ndarray:
    '''
    - specific angular momentum about Earth summed over both craft.
    - proportional to total L for equal masses
    - proportionality cancels in relative comparisons
    '''
    return np.cross(state.a[:3], state.a[3:]) + np.cross(state.b[:3], state.b[3:])


def separation(state: PhysicsState) -> float:
    return float(np.linalg.norm(state.b[:3] - state.a[:3]))