from events import ChangePhysicsEvent
from physics_engine import PhysicsState, PhysicsStepResult, PhysicsSystem
from scipy.integrate import solve_ivp
from utils import gravity_accel, MU_EARTH
import numpy as np


class OrbitSystem(PhysicsSystem):
    '''
    Advances both spacecraft along two-body keplerian orbits under earth's point
    mass gravity using adaptive numerical integration using scipy solve_ivp with 
    DOP853

    macro time scale
    '''

    def __init__(self, mu=MU_EARTH, rtol=1e-11, atol=1e-13):
        self.mu, self.rtol, self.atol = mu, rtol, atol

    def _rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        # given current time t and state vector y, what is dy/dt right now?
        
        # unpack the 12-element combined state vector
        ya = y[:6]
        yb = y[6:]

        # assemble the time-derivative vector for each spacecraft
        da = np.concatenate((ya[3:6], gravity_accel(ya[:3], self.mu)))
        db = np.concatenate((yb[3:6], gravity_accel(yb[:3], self.mu)))

        # concatenating da and db returns the 12-element derivative vector that
        # DOP853 needs to interpolate and step y
        return np.concatenate((da, db))

    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        r_c = state.contact_radius_m

        # already inside contact radius, enter micro immediately
        if np.linalg.norm(state.b[:3] - state.a[:3]) < r_c:
            return PhysicsStepResult(
                state=state.copy(), 
                steps_taken=0,
                events=[ChangePhysicsEvent("contact_enter")]
            )

        # define as a zero-crossing detector 
        # return value is positive when the craft are farther apart than 
        # contact_radius_m, zero right on the boundary, and negative inside it
        def contact_event(t: float, y: np.ndarray) -> float:
            dist = np.linalg.norm(y[6:9] - y[:3])
            return float(dist - r_c)

        # tells solve_ivp to halt integration immediately if the event triggers 
        # rather than continuing past overlap.
        contact_event.terminal  = True  # type: ignore[attr-defined]

        # trigger only when the event function crosses zero from positive to 
        # negative (decreasing):      
        contact_event.direction = -1    # type: ignore[attr-defined]

        sol = solve_ivp(
            self._rhs, 
            (state.t, state.t + dt),
            np.concatenate((state.a, state.b)),
            events=contact_event, 
            method="DOP853",
            rtol=self.rtol, 
            atol=self.atol,
            max_step=min(dt, 2.0) # kinda kludge-y test fix, would need refactor
        )

        print(f"steps={len(sol.t)-1}  t_events={sol.t_events}")

        if not sol.success:
            raise RuntimeError(f"Orbit step failed on solve_ivp: {sol.message}")

        # extract the exit state and event flag:
        hit = len(sol.t_events[0]) > 0
        if hit:
            # contact projected, advance to contact boundary only
            t_out = float(sol.t_events[0][0])
            y_out = sol.y_events[0][0]
        else:
            # no contact so advance to full time window end
            t_out = float(sol.t[-1])
            y_out = sol.y[:, -1]

        return PhysicsStepResult(
            state=PhysicsState(
                t=t_out,
                a=y_out[:6].copy(), 
                b=y_out[6:].copy(),
                contact_radius_m=r_c
            ),
            steps_taken=max(1, len(sol.t) - 1),

            # tells simulator whether or not to switch over
            events=[ChangePhysicsEvent("contact_enter")] if hit else []
        )