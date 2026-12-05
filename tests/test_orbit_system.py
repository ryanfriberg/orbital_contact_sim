import numpy as np
import pytest
from physics_engine import PhysicsState
from events import ChangePhysicsEvent


def test_no_contact(fast_orbit, far_apart_state):
    result = fast_orbit.step(far_apart_state, dt=10.0)
    assert(result.state.t == pytest.approx(10.0, abs=1e-6))
    assert(result.events == [])


def test_initial_overlap_trigger(fast_orbit, circular_a):
    b = circular_a.copy()
    b[1] += 1.0 # 1 m apart, inside r_c=5
    state = PhysicsState(t=0.0, a=circular_a, b=b, contact_radius_m=5.0)
    result = fast_orbit.step(state, dt=10.0)
    assert(result.steps_taken == 0)
    assert(result.state.t == state.t)
    assert(any(ev == ChangePhysicsEvent("contact_enter") for ev in result.events))


def test_contact_event_boundary(fast_orbit, circular_a):
    # head-on approach in z, event should fire and stop
    b = circular_a.copy()
    b[2] = 100.0  # 100 m above
    b[5] = -1.0   # closing in z at 1 m/s
    state = PhysicsState(t=0.0, a=circular_a, b=b, contact_radius_m=5.0)

    result = fast_orbit.step(state, dt=200.0)
    dist = float(np.linalg.norm(result.state.b[:3] - result.state.a[:3]))
    
    assert(any(ev == ChangePhysicsEvent("contact_enter") for ev in result.events))
    assert(abs(dist - 5.0) < 1e-4)
    assert(result.state.t < 200.0) # halted early