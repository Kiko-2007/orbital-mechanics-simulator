"""
Third-Body Perturbation: Lunar Gravitational Influence
=======================================================
The Moon's gravity perturbs the satellite's two-body Keplerian orbit.
For GEO / HEO satellites this is a significant effect; in LEO it is small
but measurable over long propagation arcs.

The disturbing acceleration on the satellite (in ECI, with Earth at origin):
    a_3b = μ_Moon · [ (r_Moon − r_sat) / |r_Moon − r_sat|³  −  r_Moon / |r_Moon|³ ]

The second term (indirect) accounts for the accelerating reference frame
(Earth is also attracted toward the Moon).

Moon position model:
    Simplified circular orbit with mean inclination to the equator (23.4°).
    For higher fidelity, replace with a full ephemeris (e.g. DE430).

Reference:
    Bate, Mueller & White (1971), §9.3
    Montenbruck & Gill (2000), §3.4
    Battin (1999), §8.1
"""

import numpy as np
from constants import MU_MOON, A_MOON, OMEGA_MOON, INC_MOON


def moon_position_eci(t: float) -> np.ndarray:
    """
    Approximate Moon position in ECI frame [m].

    Uses a simplified circular orbit with fixed inclination to the equator.
    Epoch (t=0) places the Moon on the +x axis of the equatorial plane.

    For a production simulator, replace this with JPL DE430/DE440 ephemeris
    via the `jplephem` or `astropy` libraries.

    Args:
        t: Time since epoch [s]

    Returns:
        Moon ECI position vector [x, y, z]  [m]
    """
    theta = OMEGA_MOON * t     # Mean anomaly (circular orbit)

    # Orbit in the inclined plane, then rotate to equatorial
    x =  A_MOON * np.cos(theta)
    y =  A_MOON * np.sin(theta) * np.cos(INC_MOON)
    z =  A_MOON * np.sin(theta) * np.sin(INC_MOON)

    return np.array([x, y, z])


def lunar_acceleration(r_vec: np.ndarray, t: float) -> np.ndarray:
    """
    Third-body gravitational acceleration due to the Moon in ECI frame.

    Equation of motion (point-mass model):
        a_3b = μ_M · [ d/|d|³  −  s/|s|³ ]
    where:
        d = r_Moon − r_sat  (satellite → Moon vector)
        s = r_Moon          (Earth → Moon vector)

    The indirect term (−μ_M · s/|s|³) keeps the ECI frame quasi-inertial
    by correcting for the fact that Earth itself accelerates toward the Moon.

    Args:
        r_vec: Satellite ECI position [m]
        t:     Time since epoch [s]

    Returns:
        Lunar perturbation acceleration [m s⁻²]
    """
    r_moon = moon_position_eci(t)

    d_vec = r_moon - r_vec
    d_mag = np.linalg.norm(d_vec)
    s_mag = np.linalg.norm(r_moon)

    # Direct attraction + indirect (frame) correction
    return MU_MOON * (d_vec / d_mag**3 - r_moon / s_mag**3)


def lunar_perturbation_magnitude(altitude_m: float, t: float = 0.0) -> float:
    """
    Approximate magnitude of the lunar perturbation acceleration [m s⁻²].
    Useful for a quick assessment of how significant the Moon is for a given orbit.

    Args:
        altitude_m: Orbital altitude [m]
        t:          Time [s]

    Returns:
        |a_lunar| [m s⁻²]
    """
    from constants import R_EARTH
    # Use a position on the +x axis at the given altitude
    r_vec = np.array([R_EARTH + altitude_m, 0.0, 0.0])
    return np.linalg.norm(lunar_acceleration(r_vec, t))
