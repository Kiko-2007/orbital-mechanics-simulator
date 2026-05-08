"""
Atmospheric Drag Perturbation Model
=====================================
Models aerodynamic drag force on a satellite moving through the upper atmosphere.

The drag deceleration:
    a_drag = −(1/2) · ρ(h) · (C_D · A/m) · |v_rel| · v_rel

where v_rel is velocity relative to the co-rotating atmosphere:
    v_rel = v_ECI − ω_E × r

The atmosphere is modelled as a piecewise exponential:
    ρ(h) = ρ_ref · exp(−(h − h_ref) / H_scale)

Reference:
    Bate, Mueller & White (1971), §8.6
    Vallado (2013), §8.6.2, Table 8-4 (US Std Atmosphere 1976)
    King-Hele (1987), Satellite Orbits in an Atmosphere
"""

import numpy as np
from constants import R_EARTH, OMEGA_E, ATMO_LAYERS


def atmospheric_density(altitude_m: float) -> float:
    """
    Compute air density from a piecewise exponential atmosphere model.

    Selects the appropriate layer based on altitude and applies:
        ρ = ρ_ref · exp(−(h − h_ref) / H)

    Args:
        altitude_m: Geometric altitude above the Earth's surface [m]

    Returns:
        Air density [kg m⁻³], 0.0 above the model ceiling (~1000 km)
    """
    h = altitude_m
    if h < 0.0:
        h = 0.0
    if h > ATMO_LAYERS[-1, 0]:
        return 0.0

    # Find the highest base altitude that is ≤ h
    idx = np.searchsorted(ATMO_LAYERS[:, 0], h, side="right") - 1
    idx = max(0, min(idx, len(ATMO_LAYERS) - 1))

    h_ref, rho_ref, H = ATMO_LAYERS[idx]
    return rho_ref * np.exp(-(h - h_ref) / H)


def drag_acceleration(
    r_vec: np.ndarray,
    v_vec: np.ndarray,
    cd: float = 2.2,
    area_mass_ratio: float = 0.01,
) -> np.ndarray:
    """
    Compute the aerodynamic drag acceleration in ECI frame.

    The atmosphere co-rotates with Earth at angular velocity ω_E, so the
    effective drag velocity is relative to the rotating air mass:
        v_rel = v_ECI − ω_E × r_ECI

    Args:
        r_vec:           ECI position vector [m]
        v_vec:           ECI velocity vector [m s⁻¹]
        cd:              Drag coefficient (dimensionless, typically 2.0–2.4)
        area_mass_ratio: Effective area / mass  [m² kg⁻¹]
                         ≈ 0.01 for a compact satellite (~100 kg, 1 m²)
                         ≈ 0.05 for a solar-panel-heavy spacecraft

    Returns:
        Drag acceleration vector [m s⁻²] opposing relative motion
    """
    altitude = np.linalg.norm(r_vec) - R_EARTH
    rho = atmospheric_density(altitude)

    if rho == 0.0:
        return np.zeros(3)

    # Velocity of atmosphere at satellite position (ω_E × r, z-component only)
    omega_E_vec = np.array([0.0, 0.0, OMEGA_E])
    v_atmo = np.cross(omega_E_vec, r_vec)

    v_rel     = v_vec - v_atmo
    v_rel_mag = np.linalg.norm(v_rel)

    if v_rel_mag < 1e-10:
        return np.zeros(3)

    # a = −(1/2) · ρ · (C_D · A/m) · |v_rel| · v̂_rel
    return -0.5 * rho * cd * area_mass_ratio * v_rel_mag * v_rel


def ballistic_coefficient(mass_kg: float, cd: float, area_m2: float) -> float:
    """
    Ballistic coefficient β = m / (C_D · A)  [kg m⁻²].

    Higher β means less drag deceleration for the same atmospheric density.

    Args:
        mass_kg: Satellite dry mass [kg]
        cd:      Drag coefficient
        area_m2: Reference area [m²]

    Returns:
        Ballistic coefficient [kg m⁻²]
    """
    return mass_kg / (cd * area_m2)


def orbital_decay_rate(altitude_m: float, a: float, e: float,
                       cd: float = 2.2, area_mass_ratio: float = 0.01) -> float:
    """
    Approximate secular rate of semi-major axis decay due to drag.

    From Bate et al. §8.6, first-order for near-circular orbit:
        da/dt ≈ −ρ · (C_D · A/m) · sqrt(MU · a)

    Args:
        altitude_m:      Mean orbital altitude [m]
        a:               Semi-major axis [m]
        e:               Eccentricity
        cd:              Drag coefficient
        area_mass_ratio: Area-to-mass ratio [m² kg⁻¹]

    Returns:
        da/dt [m s⁻¹]  (negative — orbit decays)
    """
    from constants import MU
    rho = atmospheric_density(altitude_m)
    v_c = np.sqrt(MU / a)                   # Approximate circular velocity
    return -rho * cd * area_mass_ratio * v_c**2
