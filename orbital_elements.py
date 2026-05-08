"""
Orbital element conversions between ECI Cartesian state vectors and
classical Keplerian elements.

Theory:
    Bate, Mueller & White (1971), Chapter 2, Algorithms 4.1–4.2
    Vallado (2013), Chapter 2, Algorithms 9–10

Elements convention:
    a     Semi-major axis          [m]
    e     Eccentricity             [-]
    i     Inclination              [rad]  0 ≤ i ≤ π
    raan  Right ascension of AN    [rad]  0 ≤ Ω < 2π
    argp  Argument of perigee      [rad]  0 ≤ ω < 2π
    nu    True anomaly             [rad]  0 ≤ ν < 2π
"""

import numpy as np
from constants import MU


def _rot1(angle: float) -> np.ndarray:
    """Rotation matrix about the x-axis by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def _rot3(angle: float) -> np.ndarray:
    """Rotation matrix about the z-axis by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def oe_to_eci(a: float, e: float, i: float, raan: float,
              argp: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert classical Keplerian elements to ECI Cartesian state.

    Transformation path: OE → Perifocal (PQW) → ECI
    Q_pqw_eci = R3(-Ω) · R1(-i) · R3(-ω)

    Args:
        a:    Semi-major axis [m]
        e:    Eccentricity
        i:    Inclination [rad]
        raan: Right ascension of ascending node Ω [rad]
        argp: Argument of perigee ω [rad]
        nu:   True anomaly ν [rad]

    Returns:
        r_eci: Position vector in ECI [m]
        v_eci: Velocity vector in ECI [m/s]
    """
    p = a * (1.0 - e**2)                      # Semilatus rectum
    r = p / (1.0 + e * np.cos(nu))            # Orbit radius

    # State in perifocal (PQW) frame
    r_pqw = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pqw = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    # Rotation: PQW → ECI  (transpose of ECI→PQW)
    Q = _rot3(-raan) @ _rot1(-i) @ _rot3(-argp)

    return Q @ r_pqw, Q @ v_pqw


def eci_to_oe(r_vec: np.ndarray, v_vec: np.ndarray) -> dict:
    """
    Convert ECI Cartesian state to classical Keplerian elements.

    Handles circular, equatorial, and retrograde orbits via tolerance checks.
    Undefined elements (e.g., RAAN for equatorial orbit) are returned as 0.

    Args:
        r_vec: Position vector in ECI [m]
        v_vec: Velocity vector in ECI [m/s]

    Returns:
        Dictionary with keys: a, e, i, raan, argp, nu, h, energy
    """
    r     = np.linalg.norm(r_vec)
    v     = np.linalg.norm(v_vec)
    r_hat = r_vec / r

    K = np.array([0.0, 0.0, 1.0])              # ECI z-axis (north pole direction)

    h_vec = np.cross(r_vec, v_vec)             # Specific angular momentum [m² s⁻¹]
    h     = np.linalg.norm(h_vec)

    n_vec = np.cross(K, h_vec)                 # Node vector (points to AN)
    n     = np.linalg.norm(n_vec)

    energy = 0.5 * v**2 - MU / r              # Specific orbital energy [J kg⁻¹]

    # Eccentricity vector (Bate et al. Eq. 2.4-3)
    e_vec = ((v**2 - MU / r) * r_vec - np.dot(r_vec, v_vec) * v_vec) / MU
    e     = np.linalg.norm(e_vec)

    # Semi-major axis from vis-viva (hyperbolic orbit: energy > 0)
    a = -MU / (2.0 * energy)

    # Inclination: angle between h and K
    i = np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0))

    # Right ascension of ascending node
    if n > 1e-10:
        raan = np.arccos(np.clip(n_vec[0] / n, -1.0, 1.0))
        if n_vec[1] < 0:
            raan = 2.0 * np.pi - raan
    else:
        raan = 0.0                             # Equatorial orbit: RAAN undefined → 0

    # Argument of perigee
    if n > 1e-10 and e > 1e-10:
        argp = np.arccos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0))
        if e_vec[2] < 0:
            argp = 2.0 * np.pi - argp
    else:
        argp = 0.0

    # True anomaly
    if e > 1e-10:
        nu = np.arccos(np.clip(np.dot(e_vec, r_vec) / (e * r), -1.0, 1.0))
        if np.dot(r_vec, v_vec) < 0:
            nu = 2.0 * np.pi - nu
    else:
        # Circular orbit: measure from ascending node
        nu = np.arccos(np.clip(np.dot(n_vec, r_vec) / (n * r), -1.0, 1.0))
        if r_vec[2] < 0:
            nu = 2.0 * np.pi - nu

    return {
        "a":      a,
        "e":      e,
        "i":      i,
        "raan":   raan,
        "argp":   argp,
        "nu":     nu,
        "h":      h,
        "energy": energy,
    }


def elements_time_series(states: np.ndarray) -> dict:
    """
    Compute orbital elements at every time step from a state history.

    Args:
        states: Array of shape (N, 6) — [x, y, z, vx, vy, vz] rows

    Returns:
        Dictionary mapping element name → 1-D array of length N
    """
    keys = ["a", "e", "i", "raan", "argp", "nu", "h", "energy"]
    result = {k: np.empty(len(states)) for k in keys}

    for idx, state in enumerate(states):
        oe = eci_to_oe(state[:3], state[3:])
        for k in keys:
            result[k][idx] = oe[k]

    return result
