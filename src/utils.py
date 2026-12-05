import numpy as np

MU_EARTH    = 3.986004418e14  # m^3 / s^2
R_EARTH_LEO = 7000e3
AXIS_NAMES  = ["X", "Y", "Z"]

def gravity_accel(r: np.ndarray, mu: float = MU_EARTH) -> np.ndarray:
    r_norm = np.linalg.norm(r)
    return -mu * r / (r_norm ** 3)