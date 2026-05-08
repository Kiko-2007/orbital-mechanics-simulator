"""
J2 Perturbation: Gravitational Acceleration due to Earth's Oblateness
======================================================================
Earth is not a perfect sphere — the equatorial bulge causes the J2 effect,
the dominant non-Keplerian perturbation for LEO satellites.

Secular effects on orbital elements (first-order, circular orbit):
    dΩ/dt  = -(3/2) · n · J2 · (R_E/p)² · cos(i)       [RAAN drift]
    dω/dt  = +(3/4) · n · J2 · (R_E/p)² · (5cos²i − 1) [apsidal drift]
    dM/dt  = n + (3/4) · n · J2 · (R_E/p)² · sqrt(1−e²) · (3cos²i − 1)

Reference:
    Bate, Mueller & White (1971), §9.2, Eq. 9.2-9
    Montenbruck & Gill (2000), §3.2
"""

import numpy as np
from constants import MU, R_EARTH, J2


def j2_acceleration(r_vec: np.ndarray) -> np.ndarray:
    """
    Compute the J2 gravitational perturbation acceleration in ECI frame.

    Derived from the first-order expansion of Earth's geopotential:
        U_J2 = -(MU · J2 · R_E²) / (2r³) · (3sin²φ − 1)
    where φ is the geocentric latitude. Differentiating w.r.t. x, y, z gives:

        a_x = −(3/2) · J2 · MU · R_E² / r⁵ · x · [1 − 5(z/r)²]
        a_y = −(3/2) · J2 · MU · R_E² / r⁵ · y · [1 − 5(z/r)²]
        a_z = −(3/2) · J2 · MU · R_E² / r⁵ · z · [3 − 5(z/r)²]

    Args:
        r_vec: ECI position vector [x, y, z]  [m]

    Returns:
        J2 acceleration vector [ax, ay, az]  [m s⁻²]
    """
    x, y, z = r_vec
    r2 = x**2 + y**2 + z**2
    r  = np.sqrt(r2)

    factor  = -1.5 * J2 * MU * R_EARTH**2 / r**5
    z_r_sq  = z**2 / r2      # (z/r)²

    return np.array([
        factor * x * (1.0 - 5.0 * z_r_sq),
        factor * y * (1.0 - 5.0 * z_r_sq),
        factor * z * (3.0 - 5.0 * z_r_sq),
    ])


def raan_drift_rate(a: float, e: float, i: float) -> float:
    """
    Analytical first-order RAAN drift rate due to J2 [rad s⁻¹].

    dΩ/dt = −(3/2) · n · J2 · (R_E/p)² · cos(i)

    Args:
        a: Semi-major axis [m]
        e: Eccentricity
        i: Inclination [rad]

    Returns:
        dΩ/dt in rad s⁻¹  (negative for prograde orbits)
    """
    n = np.sqrt(MU / a**3)          # Mean motion
    p = a * (1.0 - e**2)            # Semilatus rectum
    return -1.5 * n * J2 * (R_EARTH / p)**2 * np.cos(i)


def argp_drift_rate(a: float, e: float, i: float) -> float:
    """
    Analytical first-order argument-of-perigee drift rate due to J2 [rad s⁻¹].

    dω/dt = (3/4) · n · J2 · (R_E/p)² · (5cos²i − 1)

    Args:
        a: Semi-major axis [m]
        e: Eccentricity
        i: Inclination [rad]

    Returns:
        dω/dt in rad s⁻¹
    """
    n = np.sqrt(MU / a**3)
    p = a * (1.0 - e**2)
    return 0.75 * n * J2 * (R_EARTH / p)**2 * (5.0 * np.cos(i)**2 - 1.0)
