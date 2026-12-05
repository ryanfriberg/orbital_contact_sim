import numpy as np
from simulator import SimulationSnapshot, Simulator
from physics_engine import PhysicsState, PhysicsEngine
from systems.orbit_system import OrbitSystem
from systems.contact_system import ContactSystem
from systems.impulse_system import ImpulseSystem, Maneuver
from systems.sensor_system import ProximitySensor, SensorSystem
from viz import animate_live
from typing import Callable
from utils import MU_EARTH, R_EARTH_LEO


def build_initial_state(mu = MU_EARTH, r = R_EARTH_LEO):
    v_circ = float(np.sqrt(mu / r))
    n   = float(np.sqrt(mu / r**3))  # mean motion ≈ 1.078e-3 rad/s
    r_c = 5.0

    # cross-track offset, z(T/4) = v_z0/n
    # v_z0 = n·r_c makes contact land exactly at T/4
    z_0  = 500.0    # initial gap (m) — also controls contact velocity
    v_z0 = n * r_c  

    state_a = np.array([r, 0.0, 0.0,   0.0, v_circ, 0.0])
    state_b = np.array([r, 0.0, z_0,   0.0, v_circ, v_z0])

    return PhysicsState(t=0.0, a=state_a, b=state_b, contact_radius_m=r_c)


def make_initial_state_realtime(mu = MU_EARTH, r = R_EARTH_LEO):
    v_circ = float(np.sqrt(mu / r))
    state_a = np.array([r, 0.0,  0.0, 0.0, v_circ,  0.0])
    state_b = np.array([r, 0.0, 10.0, 0.0, v_circ, -1.0])
    return PhysicsState(t=0.0, a=state_a, b=state_b, contact_radius_m=5.0)    


def main(live: bool = True, max_sim_frames: int | None = None) -> None:
    state0 = build_initial_state()
    impulse = ImpulseSystem([
        Maneuver(
            t_start=2000.0,
            delta_v=np.array([0.0, 0.5, 0.0]),   # 0.5 m/s prograde
            target="b",
            label="B prograde burn",
        ),
    ])
    
    orbit   = OrbitSystem()
    contact = ContactSystem(
        mass_a=1000.0, 
        mass_b=1000.0,
        stiffness_n_per_m=5000.0,
        damping_n_s_per_m=1500.0,
        dt_sub=0.002
    )
    sensor = SensorSystem(
        ProximitySensor(max_range_m=200.0, threshold_m=20.0, sample_interval_s=0.5)
    )

    macro = PhysicsEngine([impulse, orbit, sensor])   # maneuver FIRST
    micro = PhysicsEngine([contact])

    sim = Simulator(
        macro=macro, 
        micro=micro, 
        state=state0,
        dt_macro=20.0, 
        dt_micro=0.05,
    )

    if live:
        animate_live(sim, interval_ms=20, max_frames=max_sim_frames)
    else:
        sim.run(max_frames=max_sim_frames)


if __name__ == "__main__":
    main()