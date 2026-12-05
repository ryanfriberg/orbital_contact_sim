from collections import deque
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from physics_engine import PhysicsMode
from simulator import SimulationSnapshot

from collections import deque
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from utils import MU_EARTH, R_EARTH_LEO, AXIS_NAMES


def _orbital_elements(state6: np.ndarray, mu: float = MU_EARTH) -> tuple[float, float]:
    # computes semi-major axis and orbital period
    r = float(np.linalg.norm(state6[:3]))
    v = float(np.linalg.norm(state6[3:]))
    if r < 1.0:
        return float("nan"), float("nan")
    eps = 0.5 * v**2 - mu / r
    if eps >= 0:
        return float("inf"), float("inf")
    a = -mu / (2 * eps)
    return a, 2 * np.pi * np.sqrt(a**3 / mu)


def animate_live(
    sim,
    sensor=None,
    interval_ms: int = 20,
    trail_len: int = 2000,
    chase_margin: float = 1.25,
    max_frames: Optional[int] = None
) -> None:
    """
    3-panel view:
    - inertial orbit (dotted earth + earth-center marker, original style)
    - chase cam — A at origin, B trajectory, w auto-zoom
    - separation vs time with red dots at contact events
    """
    prox_threshold_m = sensor.threshold_m if sensor is not None else 20.0
    
    fig, (ax_orbit, ax_chase, ax_dist) = plt.subplots(
        1, 3, figsize=(18, 4.8), constrained_layout=True)

    # inertial orbit
    earth_circle = Circle((0, 0), R_EARTH_LEO / 1e3, fill=False,
                          ls=":", lw=1, alpha=0.6)
    ax_orbit.add_patch(earth_circle)
    ax_orbit.scatter([0], [0], s=40, zorder=5, label="Earth center")
    trail_a, = ax_orbit.plot([], [], lw=1.2, color="C0",     alpha=0.75, label="Craft A")
    trail_b, = ax_orbit.plot([], [], lw=1.2, color="orange", alpha=0.75, label="Craft B")
    dot_a,   = ax_orbit.plot([], [], "o", ms=7, color="C0")
    dot_b,   = ax_orbit.plot([], [], "o", ms=4, color="orange")
    lim_km = 9500.0
    ax_orbit.set(xlim=(-lim_km, lim_km), ylim=(-lim_km, lim_km),
                 xlabel="X (km)", ylabel="Y (km)", title="Inertial Orbit")
    ax_orbit.set_aspect("equal"); ax_orbit.grid(alpha=0.3)
    ax_orbit.legend(fontsize=8, loc="upper right")

    # relative positions
    prox_circle = Circle((0, 0), prox_threshold_m, fill=False,
                         color="darkorange", lw=1.2, ls=":",
                         alpha=0.7, label=f"prox = {prox_threshold_m:g} m")
    ax_chase.add_patch(prox_circle)
    rel0 = sim.state.b[:3] - sim.state.a[:3]
    order = np.argsort(np.abs(rel0))[::-1]
    A0, A1 = int(order[0]), int(order[1])
    r0 = float(np.linalg.norm(rel0)) if float(np.linalg.norm(rel0)) > 0 else 10.0
    chase_lim = r0 * chase_margin

    contact_circle = Circle(
        (0, 0), 
        sim.state.contact_radius_m,
        fill=False, 
        color="red", 
        lw=2, 
        ls="--",
        label=f"contact r = {sim.state.contact_radius_m:g} m"
    )
    ax_chase.add_patch(contact_circle)
    ax_chase.scatter([0], [0], s=80, color="C0", zorder=5, label="Craft A")
    chase_trail, = ax_chase.plot([], [], lw=1.4, color="orange", label="B trajectory")
    chase_dot,   = ax_chase.plot([], [], "o", ms=10, color="orange", zorder=6)
    ax_chase.axhline(0, color="k", lw=0.4, alpha=0.4)
    ax_chase.axvline(0, color="k", lw=0.4, alpha=0.4)
    ax_chase.set(xlim=(-chase_lim, chase_lim), ylim=(-chase_lim, chase_lim),
                 xlabel=f"d{AXIS_NAMES[A1]} (m)", ylabel=f"d{AXIS_NAMES[A0]} (m)",
                 title="Chase Cam Relative P (A at origin)")
    ax_chase.set_aspect("equal"); ax_chase.grid(alpha=0.3)
    ax_chase.legend(fontsize=8, loc="upper right")

    prox_badge = ax_chase.text(
        0.03, 0.97, "", transform=ax_chase.transAxes,
        fontsize=12, fontweight="bold", color="crimson",
        va="top", ha="left", zorder=10,
    )

    # separation vs time
    dist_line, = ax_dist.plot([], [], lw=1.8, color="purple", label="|B - A|")
    ax_dist.axhline(sim.state.contact_radius_m, color="red", ls="--", lw=1.2,
                    label=f"r_c = {sim.state.contact_radius_m:g} m")
    contact_scatter = ax_dist.scatter([], [], color="red", s=45, zorder=5,
                                       label="contact events")
    ax_dist.set(xlabel="Sim Time (s)", ylabel="Distance (m)",
                title="Separation vs Time")
    ax_dist.legend(fontsize=8, loc="upper right"); ax_dist.grid(alpha=0.3)

    status = fig.suptitle("", fontsize=10.5)

    # history
    t_h  = deque(maxlen=trail_len)
    xa_h, ya_h, xb_h, yb_h = (deque(maxlen=trail_len) for _ in range(4))
    rel0_h, rel1_h, rel2_h = (deque(maxlen=trail_len) for _ in range(3))
    dist_h = deque(maxlen=trail_len)
    contact_windows: list[tuple[float, float]] = []
    current_enter: Optional[float] = None

    paused_at = {"rate": sim.time_rate}
    def on_key(event):
        if event.key == ' ':
            if sim.time_rate > 0:
                paused_at["rate"] = sim.time_rate
                sim.set_time_rate(0.0)
            else:
                sim.set_time_rate(paused_at["rate"])
        elif event.key in ('d'):
            sim.set_time_rate(sim.time_rate * 2 if sim.time_rate > 0 else paused_at["rate"] * 2)
        elif event.key == 'a':
            sim.set_time_rate(sim.time_rate / 2 if sim.time_rate > 0 else paused_at["rate"] / 2)
        elif event.key == 'r':
            sim.set_time_rate(1.0)
    fig.canvas.mpl_connect('key_press_event', on_key)

    def frame_gen():
        f = 0
        while max_frames is None or f < max_frames:
            yield sim.step_once()
            f += 1

    def update(snap):
        nonlocal current_enter
        if snap is None:
            return ()

        sa, sb = snap.state.a, snap.state.b
        rel = sb[:3] - sa[:3]
        dist = float(np.linalg.norm(rel))
        in_contact = (snap.mode.value == "micro")

        prox = snap.sensors.get("proximity")
        prox_active = prox is not None and prox.range_m < prox_threshold_m
        prox_str = ""
        if prox is not None:
            alert = "  ●" if prox_active else ""
            prox_str = f"  |  prox = {prox.range_m:6.2f} m{alert}"

        # passive contact tracking for red dots on panel 3
        if in_contact and current_enter is None:
            current_enter = float(snap.t)
        elif not in_contact and current_enter is not None:
            contact_windows.append((current_enter, float(snap.t)))
            current_enter = None

        aA, TA = _orbital_elements(sa)
        aB, TB = _orbital_elements(sb)
        dA = (aB - aA) if (np.isfinite(aA) and np.isfinite(aB)) else float("nan")
        dT = (TB - TA) if (np.isfinite(TA) and np.isfinite(TB)) else float("nan")

        t_h.append(float(snap.t))
        xa_h.append(sa[0] / 1e3); ya_h.append(sa[1] / 1e3)
        xb_h.append(sb[0] / 1e3); yb_h.append(sb[1] / 1e3)
        rel0_h.append(float(rel[0])); rel1_h.append(float(rel[1])); rel2_h.append(float(rel[2]))
        dist_h.append(dist)

        # panel 1
        trail_a.set_data(list(xa_h), list(ya_h))
        trail_b.set_data(list(xb_h), list(yb_h))
        dot_a.set_data([xa_h[-1]], [ya_h[-1]])
        dot_b.set_data([xb_h[-1]], [yb_h[-1]])

        # panel 2
        rel_hists = [rel0_h, rel1_h, rel2_h]
        chase_trail.set_data(list(rel_hists[A1]), list(rel_hists[A0]))
        chase_dot.set_data([float(rel[A1])], [float(rel[A0])])
        cur_max = max(
            max((abs(v) for v in rel_hists[A0]), default=0.0),
            max((abs(v) for v in rel_hists[A1]), default=0.0),
            r0,
        )
        new_lim = cur_max * chase_margin
        ax_chase.set_xlim(-new_lim, new_lim)
        ax_chase.set_ylim(-new_lim, new_lim)

        if prox_active:
            ax_chase.set_facecolor("#ffe3e3")
            prox_badge.set_text(f"● PROXIMITY  {prox.range_m:5.1f} m")
        else:
            ax_chase.set_facecolor("white")
            prox_badge.set_text("")        

        # panel 3
        dist_line.set_data(list(t_h), list(dist_h))
        mark_t, mark_d = [], []
        for te, tx in contact_windows:
            mark_t.extend([te, tx]); mark_d.extend([sim.state.contact_radius_m] * 2)
        if current_enter is not None:
            mark_t.append(current_enter); mark_d.append(sim.state.contact_radius_m)
        if mark_t:
            contact_scatter.set_offsets(np.column_stack([mark_t, mark_d]))
        ax_dist.set_xlim(t_h[0], max(t_h[-1], t_h[0] + 1.0))
        ax_dist.set_ylim(0, (max(dist_h) if dist_h else r0) * 1.1)

        # status
        rate_str = f"  |  rate={sim.time_rate:.2f}x" if sim.time_rate != 1.0 else ""
        n_contacts = len(contact_windows) + (1 if current_enter is not None else 0)
        status.set_text(
            f"Mode: {snap.mode.value.upper()}  |  t = {snap.t:8.2f} s  |  "
            f"dist = {dist:7.2f} m{rate_str}"
            f"{prox_str}  |  "
            f"contacts: {n_contacts}  |  "
        )

        return (
            trail_a, 
            trail_b, 
            dot_a, 
            dot_b,
            chase_trail, 
            chase_dot,
            dist_line, 
            contact_scatter, 
            prox_badge,
            status
        )

    _ = FuncAnimation(fig, update, frames=frame_gen,
                      interval=interval_ms, blit=False, repeat=False,
                      cache_frame_data=False)
    plt.show()




from dataclasses import dataclass, field
import numpy as np

from physics_engine import PhysicsState, PhysicsStepResult, PhysicsSystem


@dataclass(frozen=True)
class ProximityReading:
    t: float
    range_m: float
    range_rate_mps: float
    in_threshold: bool # range < threshold_m
    in_range: bool     # range < max_range_m


@dataclass
class ProximitySensor:
    max_range_m: float = 200.0
    threshold_m: float = 20.0
    sample_interval_s: float = 0.5

    _last: ProximityReading | None = None
    _last_t: float = -1e9

    def sample(self, state: PhysicsState) -> ProximityReading:
        if (self._last is not None
                and state.t - self._last_t < self.sample_interval_s):
            return self._last

        rel   = state.b[:3] - state.a[:3]
        dist  = float(np.linalg.norm(rel))
        n_hat = rel / dist if dist > 1e-12 else np.array([1.0, 0.0, 0.0])
        rate  = float(np.dot(state.b[3:] - state.a[3:], n_hat))

        reading = ProximityReading(
            t=state.t,
            range_m=dist,
            range_rate_mps=rate,
            in_threshold=(dist < self.threshold_m),
            in_range=(dist < self.max_range_m),
        )
        self._last, self._last_t = reading, state.t
        return reading


class SensorSystem(PhysicsSystem):
    # runs the sensor and writes its reading into state.metadata[key]
    def __init__(self, sensor: ProximitySensor, key: str = "proximity"):
        self.sensor = sensor
        self.key = key

    def step(self, state: PhysicsState, dt: float) -> PhysicsStepResult:
        reading = self.sensor.sample(state)
        new_state = state.copy()
        new_state.metadata[self.key] = reading
        return PhysicsStepResult(
            state=new_state,
            steps_taken=0,
            metadata={self.key: reading},
        )    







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