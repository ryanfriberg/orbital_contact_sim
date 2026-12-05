from dataclasses import dataclass, field
from physics_engine import PhysicsEngine, PhysicsMode, PhysicsState, PhysicsStepResult
from events import ChangePhysicsEvent, SimulationEvent
import numpy as np
from typing import Callable, Any, assert_never


@dataclass
class SimulationSnapshot:
    frame: int
    t:     float

    mode:   PhysicsMode
    state:  PhysicsState
    events: list[SimulationEvent]

    n_macro_frames:   int
    n_micro_substeps: int

    metadata: dict[str, Any] = field(default_factory=dict)


class Simulator:
    macro: PhysicsEngine
    micro: PhysicsEngine
    state: PhysicsState

    dt_micro: float
    dt_macro: float

    max_micro_frames: int

    mode: PhysicsMode = PhysicsMode.macro
    frame:       int  = 0
    n_macro:     int  = 0
    n_micro_sub: int  = 0
    running:     bool = False

    _micro_frame_count: int = 0

    def __init__(
        self, 
        macro, 
        micro, 
        state, 
        *,
        dt_macro=20.0, 
        dt_micro=0.05,
        max_micro_frames=10_000
    ):
        self.macro = macro
        self.micro = micro
        self.state = state

        self.dt_macro = dt_macro
        self.dt_micro = dt_micro
        
        self.max_micro_frames = max_micro_frames

    def step_once(self) -> SimulationSnapshot:

        if self.mode is PhysicsMode.macro:
            res = self.macro.step(self.state, self.dt_macro)
            self.n_macro += 1

        elif self.mode is PhysicsMode.micro:
            res = self.micro.step(self.state, self.dt_micro)
            self.n_micro_sub += res.steps_taken
            self._micro_frame_count += 1

        else:
            assert_never(self.mode)

        self.state = res.state

        # physics regime transition table, driven by system-emitted events
        for ev in res.events:
            if ((self.mode is PhysicsMode.macro) and 
                (ev == ChangePhysicsEvent("contact_enter"))):
                self.mode = PhysicsMode.micro
                self._micro_frame_count = 0
            
            elif ((self.mode is PhysicsMode.micro) and 
                  (ev == ChangePhysicsEvent("contact_exit"))):
                self.mode = PhysicsMode.macro

        # never let micro stall
        if ((self.mode is PhysicsMode.micro) and 
            (self._micro_frame_count > self.max_micro_frames)):
            self.mode = PhysicsMode.macro
            res.events.append(ChangePhysicsEvent("timeout"))

        snap = SimulationSnapshot(
            frame=self.frame, t=self.state.t, mode=self.mode,
            state=self.state, events=res.events,
            n_macro_frames=self.n_macro,
            n_micro_substeps=self.n_micro_sub,
        )

        self.frame += 1

        # if self.on_state is not None:  # future: recordings, logging, etc.
        #     for fn in self._on_state:
        #         fn(snap)
    
        return snap

    def run(self, max_frames: int | None = None) -> None:
        self.running = True
        f = 0
        while self.running and (max_frames is None or f < max_frames):
            self.step_once()
            f += 1