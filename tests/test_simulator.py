import pytest
import numpy as np
from physics_engine import PhysicsMode, PhysicsEngine
from systems.orbit_system import OrbitSystem
from systems.contact_system import ContactSystem
from simulator import Simulator
from helpers import separation, energy_per_kg, angular_momentum_per_kg


def make_simulator(state, dt_macro=20.0, dt_micro=0.05):
    return Simulator(
        macro=PhysicsEngine([OrbitSystem(rtol=1e-8, atol=1e-10)]),
        micro=PhysicsEngine([ContactSystem()]),
        state=state,
        dt_macro=dt_macro,
        dt_micro=dt_micro,
    )


def make_tight_simulator(state, dt_macro=20.0, dt_micro=0.05):
    # simulator with tight macro tolerances for conservation tests
    return Simulator(
        macro=PhysicsEngine([OrbitSystem(rtol=1e-10, atol=1e-12)]),
        micro=PhysicsEngine([ContactSystem()]),
        state=state,
        dt_macro=dt_macro,
        dt_micro=dt_micro,
    )


def test_macro_to_micro(make_quarter_orbit_state):
    # frame that flips macro -> micro must land state at dist == r_c
    state0 = make_quarter_orbit_state(z0=100.0)
    r_c = state0.contact_radius_m
    sim = make_tight_simulator(state0)

    for _ in range(500):
        prev_mode = sim.mode
        snap = sim.step_once()
        if prev_mode is PhysicsMode.macro and snap.mode is PhysicsMode.micro:
            d = separation(snap.state)
            assert abs(d - r_c) < 1e-3, (
                f"macro→micro transition at dist={d}, expected r_c={r_c}. "
                "solve_ivp's event should halt exactly at the boundary."
            )
            return

    pytest.fail("never entered micro within 500 frames")


def test_micro_to_macro(make_quarter_orbit_state):
    # frame that flips micro -> macro must have dist ≥ r_c.
    state0 = make_quarter_orbit_state(z0=100.0)
    r_c = state0.contact_radius_m
    sim = make_tight_simulator(state0)

    saw_micro = False
    for _ in range(1000):
        prev_mode = sim.mode
        snap = sim.step_once()
        if snap.mode is PhysicsMode.micro:
            saw_micro = True
        
        if saw_micro and prev_mode is PhysicsMode.micro and snap.mode is PhysicsMode.macro:
            d = separation(snap.state)
            assert d >= r_c - 1e-6, (
                f"micro→macro transition at dist={d} < r_c={r_c}. "
                "ContactSystem should only emit contact_exit once bodies separate."
            )
            return
    pytest.fail("micro never exited within 1000 frames")


def test_full_cycle(make_quarter_orbit_state):
    # full cycle: macro -> micro -> macro, each on a distinct frame
    sim = make_tight_simulator(make_quarter_orbit_state(z0=100.0))

    modes = []
    for _ in range(1000):
        snap = sim.step_once()
        
        if not modes or modes[-1] is not snap.mode:
            modes.append(snap.mode)
        
        if len(modes) >= 3:
            break

    assert modes == [PhysicsMode.macro, PhysicsMode.micro, PhysicsMode.macro], (
        f"mode sequence was {modes}, expected macro → micro → macro"
    )


def test_macro_energy(far_apart_state):
    # pure orbital propagation energy should be conserved
    sim = make_tight_simulator(far_apart_state)
    E0 = energy_per_kg(sim.state)

    for _ in range(50):
        snap = sim.step_once()
        E = energy_per_kg(snap.state)

        assert snap.mode is PhysicsMode.macro
        assert abs((E - E0) / E0) < 1e-8, (
            f"energy drifted during macro: E0={E0:.6e}, E={E:.6e}, "
            f"rel={abs((E-E0)/E0):.2e}"
        )


def test_macro_angular_momentum(far_apart_state):
    # pure orbital propagation, angular momentum should be conserved
    sim = make_tight_simulator(far_apart_state)
    L0 = angular_momentum_per_kg(sim.state)
    L0_mag = float(np.linalg.norm(L0))

    for _ in range(50):
        snap = sim.step_once()
        L = angular_momentum_per_kg(snap.state)
        
        assert np.linalg.norm(L - L0) < 1e-8 * L0_mag, (
            f"L drifted during macro: |ΔL|={np.linalg.norm(L-L0):.3e}, "
            f"|L0|={L0_mag:.3e}"
        )


def test_micro_angular_momentum(make_quarter_orbit_state):
    # contact forces should not change angular momentum
    sim = make_tight_simulator(make_quarter_orbit_state(z0=100.0))
    L0 = angular_momentum_per_kg(sim.state)
    L0_mag = float(np.linalg.norm(L0))

    saw_micro = saw_macro_after = False
    for _ in range(2000):
        prev_mode = sim.mode
        snap = sim.step_once()
        
        if snap.mode is PhysicsMode.micro:
            saw_micro = True
        
        if saw_micro and prev_mode is PhysicsMode.micro and snap.mode is PhysicsMode.macro:
            saw_macro_after = True
            break

    assert saw_micro and saw_macro_after, "full contact cycle did not complete"
    L_end = angular_momentum_per_kg(sim.state)
    assert np.linalg.norm(L_end - L0) < 1e-6 * L0_mag, (
        f"L drifted through contact: L0={L0}, L_end={L_end}. "
        "This would indicate an asymmetric contact-force bug."
    )


def test_micro_energy(make_quarter_orbit_state):
    # the damper must remove energy
    sim = make_tight_simulator(make_quarter_orbit_state(z0=100.0))

    E_before = None
    entered = False
    for _ in range(2000):
        prev_mode = sim.mode
        snap = sim.step_once()
        
        if prev_mode is PhysicsMode.macro and not entered:
            E_before = energy_per_kg(snap.state)
        
        if prev_mode is PhysicsMode.macro and snap.mode is PhysicsMode.micro:
            entered = True
        
        if entered and prev_mode is PhysicsMode.micro and snap.mode is PhysicsMode.macro:
            assert E_before is not None
            
            E_after = energy_per_kg(snap.state)
            delta_E = E_before - E_after
            assert delta_E > 1e-8 , (
                f"energy did not decrease through contact: "
                f"E_before={E_before:.6e}, E_after={E_after:.6e}"
            )
            return
    pytest.fail("full contact cycle did not complete")
