import numpy as np
import pytest
from physics_engine import PhysicsState
from events import ChangePhysicsEvent
from systems.contact_system import ContactSystem
from utils import R_EARTH_LEO, MU_EARTH

def setup_state(
    sep_m: float, 
    closing_mps: float, 
    r_c: float = 5.0,
    axis: str = "x"
) -> PhysicsState:
    # simple head-on setup
    v_circ = float(np.sqrt(MU_EARTH / R_EARTH_LEO))
    a = np.array([R_EARTH_LEO, 0.0, 0.0, 0.0, v_circ, 0.0])
    b = a.copy()
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    b[idx] += sep_m
    b[3 + idx] = closing_mps
    return PhysicsState(t=0.0, a=a, b=b, contact_radius_m=r_c)


def test_no_overlap_contact_force(contact_system):
    state = setup_state(sep_m=1000.0, closing_mps=0.0)
    res = contact_system.step(state, dt=0.1)
    assert(res.metadata.get("contact_force_n", 0.0) == 0.0)
    assert(res.events == [])


def test_separation_detected(contact_system):
    # must eventually emit contact_exit and stop overlapping
    state = setup_state(sep_m=4.5, closing_mps=-0.5)  # overlap 0.5 m, closing
    
    # let it bounce for a whole second of sim time
    res = contact_system.step(state, dt=1.0)
    dist = float(np.linalg.norm(res.state.b[:3] - res.state.a[:3]))

    assert(any(ev == ChangePhysicsEvent("contact_exit") for ev in res.events))
    assert(dist >= 5.0 - 1e-3)