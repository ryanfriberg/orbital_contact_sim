from events import ChangePhysicsEvent
from physics_engine import PhysicsState, PhysicsStepResult, PhysicsSystem
from utils import gravity_accel, MU_EARTH
import numpy as np


class ContactSystem(PhysicsSystem):
    # hardcoded for now
    mass_a: float = 0.0
    mass_b: float = 0.0
    
    # sping constant
    k:      float = 0.0

    # removes kinetic energy and prevents a permanent bounce.
    c:      float = 0.0
    
    dt_sub: float = 0.0
    mu:     float = MU_EARTH

    def __init__(
        self, 
        mass_a=1000., 
        mass_b=1000., 
        stiffness_n_per_m=5000., 
        damping_n_s_per_m=500., 
        dt_sub=0.002,
        mu=MU_EARTH
    ):
        self.mass_a = mass_a
        self.mass_b = mass_b
        self.k      = stiffness_n_per_m    
        self.c      = damping_n_s_per_m     
        self.dt_sub = dt_sub
        self.mu     = mu

    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        ra = state.a[:3].copy()
        va = state.a[3:].copy()
        rb = state.b[:3].copy()
        vb = state.b[3:].copy()
        t_curr, t_end = state.t, state.t + dt
        r_c = state.contact_radius_m

        f_now = peak_f = 0.0
        contact = False
        separated = 0 
        n = False
    
        while t_curr < t_end:
            n += 1

            # detect overlap when dist < contact_radius_m, 
            # overlap = contact_radius_m - dist is positive
            rel_r = rb - ra
            dist  = float(np.linalg.norm(rel_r))
            rel_v = vb - va
            n_hat = np.array([1., 0., 0.]) if dist < 1e-12 else rel_r / dist
            overlap  = max(0.0, r_c - dist)

            # compute closing speed along the contact normal
            closing_v  = -float(np.dot(rel_v, n_hat))

            if overlap > 0.0:
                contact = True            

            if overlap <= 0.0 and closing_v <= 0.0:
                separated = contact
                f_now = 0.0
                break
            
            # overlap: apply a spring-damper push w/ a repulsive force magnitude:
            # stiffness $k$ acts like a compressed spring pushing the craft apart.
            f_now = 0.0
            if (overlap > 0):
                f_now = max(0.0, self.k * overlap + self.c * closing_v)
            peak_f = max(peak_f, f_now)

            # gravity (always on, ensures sync with orbit system)
            acc_a = gravity_accel(ra, self.mu)
            acc_b = gravity_accel(rb, self.mu)

            force_b = f_now * n_hat
            force_a = -force_b
            acc_a += force_a / self.mass_a
            acc_b += force_b / self.mass_b

            # update velocities and positions
            va = va + acc_a * self.dt_sub
            vb = vb + acc_b * self.dt_sub
            ra = ra + va * self.dt_sub
            rb = rb + vb * self.dt_sub
            t_curr += self.dt_sub

        return PhysicsStepResult(
            state=PhysicsState(
                t=t_curr,
                a=np.concatenate((ra, va)),
                b=np.concatenate((rb, vb)),
                contact_radius_m=r_c,
                metadata=dict(state.metadata)
            ),
            steps_taken=n,
            events=[ChangePhysicsEvent("contact_exit")] if separated else [],
            metadata={
                "contact_force_n": f_now,
                "peak_force_n": peak_f,
                "separated": separated
            }
        )