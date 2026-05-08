# Orbital Mechanics Simulator

A postgraduate-level astrodynamics simulator written in Python, implementing high-fidelity numerical orbit propagation with multiple perturbation models, analytical transfer orbit optimisation, real TLE propagation via SGP4, and geodetic ground track visualisation.

Built as a portfolio project demonstrating the intersection of aerospace engineering theory and scientific Python.

---

## What This Project Demonstrates

| Capability | Implementation |
|---|---|
| Numerical orbit propagation | RK45 integrator (SciPy), tolerances rtol=1e-10, atol=1e-12 |
| J2 oblateness perturbation | ECI acceleration from EGM96 second zonal harmonic |
| Atmospheric drag | Piecewise exponential US Standard Atmosphere 1976 |
| Lunar third-body perturbation | Point-mass model with rotating Moon ephemeris |
| Orbital element conversions | Full OE ↔ ECI Cartesian (perifocal rotation matrices) |
| Hohmann transfer calculator | Δv budget + Tsiolkovsky propellant fraction |
| Bi-elliptic transfer | With crossover ratio analysis (r₂/r₁ > 11.94) |
| TLE parsing + SGP4 | Real satellite tracking via `sgp4` library |
| Ground track | ECI → ECEF → WGS-84 geodetic, plotted on world map |
| Conservation verification | Energy and angular momentum drift reported per run |
| CSV export | 17-column schema for downstream analysis |

---

## Physics Models

### Equations of Motion

The satellite state evolves under:

```
r̈ = −(μ/r³)·r  +  a_J2  +  a_drag  +  a_moon
```

Integrated in the Earth-Centred Inertial (ECI) frame.

### J2 Gravitational Perturbation

Earth's equatorial bulge introduces an acceleration (Bate, Mueller & White §9.2):

```
a_J2_x = −(3/2)·J₂·μ·R_E²/r⁵ · x · [1 − 5(z/r)²]
a_J2_y = −(3/2)·J₂·μ·R_E²/r⁵ · y · [1 − 5(z/r)²]
a_J2_z = −(3/2)·J₂·μ·R_E²/r⁵ · z · [3 − 5(z/r)²]
```

where J₂ = 1.08262668 × 10⁻³ (EGM96). This produces secular RAAN regression and apsidal rotation — the dominant perturbation for LEO satellites (~0.01 m/s² at 400 km).

**Analytical drift rates (first-order, circular orbit):**

```
dΩ/dt = −(3/2)·n·J₂·(R_E/p)²·cos(i)       ← RAAN regression
dω/dt = +(3/4)·n·J₂·(R_E/p)²·(5cos²i − 1) ← apsidal drift
```

For an ISS-like orbit (408 km, 51.6° inclination): **RAAN drift ≈ −5.0 deg/day**.

### Atmospheric Drag

```
a_drag = −½ · ρ(h) · (C_D·A/m) · |v_rel| · v̂_rel
```

The atmosphere co-rotates with Earth, so relative velocity accounts for Earth's rotation:

```
v_rel = v_ECI − ω_E × r
```

Atmospheric density uses a **19-layer piecewise exponential model** (US Standard Atmosphere 1976 / Vallado 2013 Table 8-4), valid from sea level to 1000 km.

### Lunar Third-Body Perturbation

```
a_moon = μ_Moon · [ (r_Moon − r) / |r_Moon − r|³  −  r_Moon / |r_Moon|³ ]
```

The indirect term corrects for the non-inertial reference frame (Earth itself accelerates toward the Moon). The Moon is modelled on a simplified circular orbit with mean inclination 23.4° to the equator.

### Hohmann Transfer

Two-impulse minimum-energy transfer between coplanar circular orbits:

```
Δv₁ = √(μ·(2/r₁ − 1/aₜ)) − √(μ/r₁)
Δv₂ = √(μ/r₂) − √(μ·(2/r₂ − 1/aₜ))
```

The **bi-elliptic transfer** (three burns via an intermediate apoapsis) becomes more efficient when r₂/r₁ > 11.94 (Chobotov 2002).

Propellant requirement from the Tsiolkovsky rocket equation:

```
Δm/m₀ = 1 − exp(−Δv / (Isp · g₀))
```

### Ground Track

ECI → ECEF rotation by GAST ≈ ω_E · t, followed by an iterative WGS-84 geodetic conversion (Bowring 1985) to latitude/longitude/altitude.

---

## Project Structure

```
orbital-mechanics-simulator/
├── main.py                   # Entry point — runs all scenarios
├── constants.py              # WGS-84, EGM96, US Std Atm constants
├── orbital_elements.py       # OE ↔ ECI Cartesian conversions
├── propagator.py             # RK45 integrator with configurable perturbations
├── hohmann.py                # Hohmann & bi-elliptic transfer calculator
├── tle_parser.py             # NORAD TLE parser + SGP4 propagation
├── ground_track.py           # ECI → geodetic → world map visualisation
├── export.py                 # CSV export (17-column schema)
├── visualisation.py          # 3-D orbit, perturbation comparison, OE panels
├── perturbations/
│   ├── j2.py                 # J2 gravitational acceleration
│   ├── drag.py               # Atmospheric drag (exponential atmosphere)
│   └── third_body.py         # Lunar point-mass perturbation
└── requirements.txt
```

---

## Installation

**Python 3.11+ required.**

```bash
git clone git@github.com:Kiko-2007/orbital-mechanics-simulator.git
cd orbital-mechanics-simulator
pip install -r requirements.txt
```

> **Cartopy (optional):** Enables a Natural Earth world map for the ground track.
> Requires the PROJ native library: `brew install proj && pip install cartopy`
> Without it, the ground track falls back to a plain lat/lon scatter plot.

---

## Running the Simulator

```bash
python main.py
```

This runs four scenarios in sequence:

1. **Perturbation analysis** — ISS-like orbit (408 km, 51.6°) propagated for 5 orbits with J2, drag, and lunar perturbations vs pure two-body. Prints conservation law verification and RAAN drift.
2. **Hohmann transfer** — LEO (400 km) → GPS orbit (20,200 km). Prints full Δv budget, propellant fraction, and renders the transfer geometry.
3. **TLE / SGP4 propagation** — Parses the bundled ISS TLE and propagates for 3 orbits.
4. **Export** — Writes `simulation.csv` and `tle_propagation.csv`.

**Output files generated:**

| File | Contents |
|---|---|
| `orbit_3d.png` | 3-D ECI trajectory, colour-coded by speed |
| `perturbation_comparison.png` | Two-body vs perturbed orbit + element drift |
| `orbital_elements.png` | All six classical elements vs time |
| `ground_track.png` | Sub-satellite latitude/longitude |
| `hohmann.png` | Transfer geometry with Δv annotations |
| `simulation.csv` | Full propagation data (17 columns) |
| `tle_propagation.csv` | SGP4 propagation of ISS TLE |

---

## Configuration

Edit the constants at the top of `main.py` to change the orbit:

```python
MISSION = {
    "a":        R_EARTH + 408e3,   # Semi-major axis (altitude above surface)
    "e":        0.0001,            # Eccentricity
    "i":        np.radians(51.6),  # Inclination [rad]
    "raan":     np.radians(0.0),   # RAAN Ω [rad]
    "argp":     np.radians(0.0),   # Argument of perigee ω [rad]
    "nu":       np.radians(0.0),   # True anomaly ν [rad]
    "n_orbits": 5,
}
```

Satellite physical parameters (for drag) are set in `PropagatorConfig`:

```python
cfg = PropagatorConfig(
    use_j2=True,
    use_drag=True,
    use_third_body=True,
    cd=2.2,                  # Drag coefficient
    area_mass_ratio=0.01,    # A/m [m²/kg]
)
```

---

## Validation

The propagator reports conservation law drift at the end of each run:

```
Energy drift        : 2.4e-05   (physical loss from drag — not numerical error)
Ang. momentum drift : 2.2e-02   (physical — J2 + drag remove angular momentum)
```

For a **two-body run** (no perturbations), energy drift < 1 × 10⁻¹⁰ and angular momentum drift < 1 × 10⁻¹⁰ over 5 orbits — confirming the integrator is working at near-machine-precision.

**RAAN drift agreement** (5-orbit ISS run):

| Source | Value |
|---|---|
| Analytical (J2 first-order) | −1.597° |
| Numerical (this simulator) | −1.608° |
| Relative error | 0.7% |

---

## References

1. **Bate, R.R., Mueller, D.D., White, J.E.** (1971). *Fundamentals of Astrodynamics*. Dover Publications.
   — Primary reference for equations of motion, J2 perturbation (§9.2), drag (§8.6), lunar perturbation (§9.3), and orbital element conversions (Chapter 2).

2. **Vallado, D.A.** (2013). *Fundamentals of Astrodynamics and Applications*, 4th ed. Microcosm Press / Springer.
   — Atmospheric density table (Table 8-4), coordinate transformations, SGP4 theory.

3. **Montenbruck, O., Gill, E.** (2000). *Satellite Orbits: Models, Methods and Applications*. Springer.
   — J2 geopotential expansion (§3.2), third-body perturbations (§3.4).

4. **Chobotov, V.A.** (2002). *Orbital Mechanics*, 3rd ed. AIAA Education Series.
   — Hohmann and bi-elliptic transfer theory (§4.4), crossover ratio.

5. **Hoots, F.R., Roehrich, R.L.** (1980). *Spacetrack Report No. 3: Models for Propagation of NORAD Element Sets*. US Air Force.
   — SGP4 algorithm specification.

6. **Bowring, B.R.** (1985). The Geodesic Line and the Normal Section. *Survey Review*, 28(218).
   — Iterative WGS-84 geodetic conversion used in `ground_track.py`.

7. **IERS Conventions** (2010). *IERS Technical Note 36*. International Earth Rotation and Reference Systems Service.
   — Earth rotation constants (ω_E, J₂, WGS-84 parameters).

---

## Dependencies

```
numpy>=1.26.0       # Array operations and linear algebra
scipy>=1.12.0       # RK45 ODE integrator (solve_ivp)
matplotlib>=3.8.0   # All visualisation
sgp4>=2.22          # SGP4/SDP4 orbit propagation from TLE
cartopy>=0.22.0     # World map ground track (optional — requires PROJ)
```

---

## Author

**Rakesh Chendika** — Aerospace Engineering (Postgraduate)

_This project is part of a portfolio targeting aerospace systems engineering roles in the UK and international space sector._
