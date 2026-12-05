# shared fixtures
import numpy as np
import pytest

from physics_engine import PhysicsState, PhysicsMode, PhysicsSystem, PhysicsStepResult, PhysicsEngine
from events import ChangePhysicsEvent, SimulationEvent
from utils import MU_EARTH, R_EARTH_LEO, gravity_accel
from systems.orbit_system import OrbitSystem
from systems.contact_system import ContactSystem
from simulator import Simulator


@pytest.fixture
def circular_a():
    # craft A on a circular LEO orbit, in the +x, moving +y
    v_circ = float(np.sqrt(MU_EARTH / R_EARTH_LEO))
    return np.array([R_EARTH_LEO, 0.0, 0.0, 0.0, v_circ, 0.0])


@pytest.fixture
def far_apart_state(circular_a):
    # two craft, 1 km apart in Y, no contact possible
    b = circular_a.copy()
    b[1] += 1000.0
    return PhysicsState(t=0.0, a=circular_a, b=b, contact_radius_m=5.0)


@pytest.fixture
def fast_orbit():
    # orbit system with test-friendly tolerances (faster)
    return OrbitSystem(rtol=1e-8, atol=1e-10)


@pytest.fixture
def contact_system():
    """Original physics params, dt_sub=0.002."""
    return ContactSystem(
        mass_a=1000.0, mass_b=1000.0,
        stiffness_n_per_m=5000.0,
        damping_n_s_per_m=1500.0,
        dt_sub=0.002,
    )


@pytest.fixture
def make_physics_engine():
    def _make(systems):
        return PhysicsEngine(systems)
    return _make


@pytest.fixture
def make_quarter_orbit_state():
    # contact occurs at T/4
    v_circ = float(np.sqrt(MU_EARTH / R_EARTH_LEO))
    
    def _make(z0: float = 500.0, r_c: float = 5.0):
        n = float(np.sqrt(MU_EARTH / R_EARTH_LEO**3))
        v_z0 = n * r_c
        a = np.array([R_EARTH_LEO, 0.0, 0.0, 0.0, v_circ, 0.0])
        b = np.array([R_EARTH_LEO, 0.0, z0, 0.0, v_circ, v_z0])
        return PhysicsState(t=0.0, a=a, b=b, contact_radius_m=r_c)
    return _make