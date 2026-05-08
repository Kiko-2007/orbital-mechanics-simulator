"""
Physical constants and Earth/Moon model parameters.

Sources:
    - IAU 2012 System of Astronomical Constants
    - WGS-84 / EGM96 Geopotential Model
    - IERS Conventions 2010
"""

import numpy as np

# ── Universal ──────────────────────────────────────────────────────────────────
G = 6.67430e-11             # Gravitational constant          [m³ kg⁻¹ s⁻²]

# ── Earth (WGS-84 / EGM96) ────────────────────────────────────────────────────
MU      = 3.986004418e14    # Earth gravitational parameter   [m³ s⁻²]
R_EARTH = 6.378137e6        # Earth equatorial radius         [m]
M_EARTH = MU / G            # Earth mass (derived)            [kg]
OMEGA_E = 7.292115085e-5    # Earth sidereal rotation rate    [rad s⁻¹]
F_EARTH = 1.0 / 298.257223563  # Earth flattening coefficient

# Zonal harmonics (EGM96) — J2 is the dominant oblateness term
J2 = 1.08262668e-3          # Second zonal harmonic (oblate)
J3 = -2.53265648e-6         # Third zonal harmonic  (pear-shape, minor)

# ── Moon ──────────────────────────────────────────────────────────────────────
MU_MOON    = 4.9048695e12   # Moon gravitational parameter    [m³ s⁻²]
A_MOON     = 3.84400e8      # Mean Earth–Moon distance        [m]
T_MOON     = 27.321661 * 86400  # Moon sidereal period        [s]
OMEGA_MOON = 2.0 * np.pi / T_MOON  # Moon mean angular rate  [rad s⁻¹]
INC_MOON   = np.radians(23.4)  # Mean inclination to equator  [rad]

# ── Sun (reference, for solar radiation pressure extension) ───────────────────
MU_SUN = 1.32712440018e20   # Sun gravitational parameter     [m³ s⁻²]
AU     = 1.495978707e11     # Astronomical unit               [m]

# ── Piecewise Exponential Atmosphere ──────────────────────────────────────────
# US Standard Atmosphere 1976 / Vallado (2013) Table 8-4
# Columns: base altitude [m], reference density [kg m⁻³], scale height [m]
ATMO_LAYERS = np.array([
    [0,        1.2250e+00, 8500.0],
    [25000,    4.0080e-02, 6349.0],
    [30000,    1.8410e-02, 6682.0],
    [40000,    3.9957e-03, 7554.0],
    [50000,    1.0269e-03, 8382.0],
    [60000,    3.0968e-04, 7714.0],
    [70000,    8.2829e-05, 6549.0],
    [80000,    1.8458e-05, 5799.0],
    [90000,    3.4159e-06, 5382.0],
    [100000,   5.9474e-07, 5877.0],
    [110000,   9.7145e-08, 7263.0],
    [120000,   2.4380e-08, 9473.0],
    [150000,   2.0703e-09, 22523.0],
    [200000,   2.7886e-10, 37105.0],
    [300000,   2.4180e-11, 53628.0],
    [400000,   3.7254e-12, 58515.0],
    [500000,   6.9670e-13, 63822.0],
    [700000,   3.6140e-14, 88667.0],
    [1000000,  3.0190e-15, 268000.0],
])
