from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from events import SimulationEvent
from typing import Any
import numpy as np


class PhysicsMode(StrEnum):
    macro = "macro"
    micro = "micro"


@dataclass 
class PhysicsState:
    # specifically hard-coded to be the two-body satellite state
    t: float
    
    # [rx, ry, rz, vx, vy, vz], SI
    a: np.ndarray
    b: np.ndarray 

    contact_radius_m: float = 0.0  # sum of radii
    metadata: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "PhysicsState":
        return PhysicsState(
            t=self.t,
            a=self.a.copy(),
            b=self.b.copy(),
            contact_radius_m=self.contact_radius_m,
            metadata=dict(self.metadata),
        )


@dataclass
class PhysicsStepResult:
    state: PhysicsState
    steps_taken: int     # per-system
    
    # since all physics passes through Simulator events can be managed per step
    # rather than giving Simulator an event bus the systems can publish in the
    # background
    events: list[SimulationEvent] = field(default_factory=list)
    
    metadata: dict[str, Any] = field(default_factory=dict) 


class PhysicsSystem(ABC):
    '''
    defines and is responsible for the computation of a specific interaction
    '''

    @abstractmethod
    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        '''
        - advance state by dt
        - returns (new_state, steps_taken).
        '''
        pass


@dataclass
class EngineStepResult:
    state: PhysicsState
    events: list[SimulationEvent]                 # merged, in system order
    systems: list[tuple[str, PhysicsStepResult]]  # (system name, result), in order
    n_systems_run: int
    steps_taken: int


class PhysicsEngine(ABC):
    # all systems must act independently (or have an integration system)
    systems: list[PhysicsSystem] = []

    def __init__(self, systems: list[PhysicsSystem] = []):
        self.systems = systems

    def step(self, state: PhysicsState, dt: float) -> EngineStepResult:
        '''
        steps all internal physics systems
        '''
        all_events:      list[SimulationEvent] = []
        per_system_res:  list[tuple[str, PhysicsStepResult]] = []

        steps = 0
        for system in self.systems:
            results = system.step(state, dt)
            state   = results.state                   # chain physics state
            steps  += results.steps_taken
            all_events.extend(results.events)
            per_system_res.append((type(system).__name__, results))
        
        return EngineStepResult(
            state=state,
            events=all_events,
            systems=per_system_res,
            n_systems_run=len(self.systems),
            steps_taken = steps
        )