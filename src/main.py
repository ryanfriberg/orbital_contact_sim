from __future__ import annotations
import time
import numpy as np

from simulator import SimulationSnapshot, Simulator
from physics_engine import PhysicsState
from systems.orbit_system import OrbitSystem
from systems.contact_system import ContactSystem
from viz import animate_live
from typing import Callable
from utils import MU_EARTH, R_EARTH


def main(live: bool = True, max_sim_frames: int | None = None) -> None:
    v_circ = float(np.sqrt(MU_EARTH / R_EARTH))  # ~7544 m/s
    s_state_a = np.array([R_EARTH, 0.0,   0.0, 0.0, v_circ,  0.0])
    s_state_b = np.array([R_EARTH, 0.0,  80.0, 0.0, v_circ, -1.0])
    state0 = PhysicsState(t=0.0, a=s_state_a, b=s_state_b, contact_radius_m=5.0)

    orbit   = OrbitSystem()
    contact = ContactSystem(
        mass_a=1000.0, 
        mass_b=1000.0,
        stiffness_n_per_m=5000.0,
        damping_n_s_per_m=1500.0,
        dt_sub=0.002
    )

    sim = Simulator(
        macro=orbit, micro=contact, state=state0,
        dt_macro=20.0, dt_micro=0.05,
    )

    if live:
        animate_live(sim, interval_ms=20, max_frames=max_sim_frames)
    else:
        sim.run(max_frames=max_sim_frames)


if __name__ == "__main__":
    main()