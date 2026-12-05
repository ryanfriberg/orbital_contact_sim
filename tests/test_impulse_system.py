# tests/test_maneuver_system.py
import numpy as np
from physics_engine import PhysicsState
from systems.impulse_system import ImpulseSystem, Maneuver


def setup_state(t: float = 0.0) -> PhysicsState:
    return PhysicsState(t=t, a=np.zeros(6), b=np.zeros(6), contact_radius_m=5.0)


def test_maneuver_fires_within_time_window():
    man = ImpulseSystem([
        Maneuver(t_start=100.0, delta_v=np.array([0.0, 1.0, 0.0]), target="b"),
    ])
    state = setup_state(t=90.0)   # window [90, 110) contains 100
    res = man.step(state, dt=20.0)

    assert np.allclose(res.state.b[3:], [0.0, 1.0, 0.0])
    assert np.allclose(res.state.a[3:], [0.0, 0.0, 0.0])
    assert res.metadata["maneuvers_fired"] == ["b@100.0s"]


def test_maneuver_does_not_fire():
    man = ImpulseSystem([
        Maneuver(t_start=100.0, delta_v=np.array([0.0, 1.0, 0.0]), target="b"),
    ])
    state = setup_state(t=0.0)             # window [0, 20) does not contain 100
    res = man.step(state, dt=20.0)

    assert np.allclose(res.state.b[3:], [0.0, 0.0, 0.0])
    assert np.allclose(res.state.a[3:], [0.0, 0.0, 0.0])
    assert res.metadata == {}
    assert res.events == []


def test_maneuver_target():
    man = ImpulseSystem([
        Maneuver(t_start=5.0, delta_v=np.array([1.0, 0.0, 0.0]), target="a"),
        Maneuver(t_start=5.0, delta_v=np.array([0.0, 0.0, 2.0]), target="b"),
    ])
    state = setup_state(t=0.0) # window [0, 10) contains both
    res = man.step(state, dt=10.0)

    assert np.allclose(res.state.a[3:], [1.0, 0.0, 0.0])
    assert np.allclose(res.state.b[3:], [0.0, 0.0, 2.0])
    assert len(res.metadata["maneuvers_fired"]) == 2