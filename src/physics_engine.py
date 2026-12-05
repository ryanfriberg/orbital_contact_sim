from abc import ABC, abstractmethod

from dataclasses import dataclass, field
from enum import StrEnum
import numpy as np


class PhysicsMode(StrEnum):
    macro = "macro"
    micro = "micro"


@dataclass 
class PhysicsState:
    # specifically hard-coded to be the two-body state
    t: float
    
    # [rx, ry, rz, vx, vy, vz], SI
    a: np.ndarray  
    b: np.ndarray 

    contact_radius_m: float = 5.0


class PhysicsSystem(ABC):
    '''
    defines and is responsible for the computation of a specific interaction
    '''

    @abstractmethod
    def step(self, state: PhysicsState, dt: float) -> tuple[PhysicsState, int]:
        '''
        - advance state by dt
        - returns (new_state, steps_taken).
        '''
        pass


class PhysicsEngine(ABC):
    systems: list[PhysicsSystem] = []

    def __init__(self, systems: list[PhysicsSystem] = []):
        self.systems = systems

    def step(self, state: PhysicsState, dt: float) -> tuple[PhysicsState, int]:
        steps = 0
        for system in self.systems:
            state, s = system.step(state, dt)
            steps += s
        return state, steps