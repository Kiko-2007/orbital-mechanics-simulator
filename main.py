"""
High-Fidelity Two-Body Orbital Mechanics Simulator
====================================================
A postgraduate-level astrodynamics simulator implementing numerical
orbit propagation with perturbation models, analytical transfer orbit
optimisation, real TLE propagation, and geodetic ground track visualisation.

Theoretical Foundations
------------------------
Equations of motion (ECI, point-mass + perturbations):

    r̈ = −(μ/r³)·r  +  a_J2  +  a_drag  +  a_moon

where:

    a_J2   = J2 oblateness correction (dominant LEO perturbation)
             Bate, Mueller & White (1971), Eq. 9.2-9

    a_drag = −½ · ρ(h) · (C_D·A/m) · |v_rel| · v_rel
             Bate, Mueller & White (1971), §8.6
             Atmospheric density from US Standard Atmosphere 1976

    a_moon = μ_Moon · [(r_Moon − r) / |r_Moon − r|³ − r_Moon / |r_Moon|³]
             Bate, Mueller & White (1971), §9.3

Integration method: Runge-Kutta 4/5 (Dormand-Prince) via SciPy solve_ivp.

Primary References
-------------------
[1] Bate, R.R., Mueller, D.D., White, J.E. (1971).
    Fundamentals of Astrodynamics. Dover Publications.
[2] Vallado, D.A. (2013).
    Fundamentals of Astrodynamics and Applications, 4th ed. Microcosm Press.
[3] Montenbruck, O., Gill, E. (2000).
    Satellite Orbits: Models, Methods and Applications. Springer.
[4] Chobotov, V.A. (2002).
    Orbital Mechanics, 3rd ed. AIAA Education Series.
[5] Hoots, F.R., Roehrich, R.L. (1980).
    Spacetrack Report No. 3: Models for Propagation of NORAD Element Sets.
[6] IERS Conventions (2010). IERS Technical Note 36.
[7] King-Hele, D.G. (1987).
    Satellite Orbits in an Atmosphere. Blackie & Son.

Author : Rakesh Chendika
"""

import sys
import numpy as np
from pathlib import Path

from constants import R_EARTH, MU
from orbital_elements import oe_to_eci
from propagator import OrbitPropagator, PropagatorConfig, print_propagation_report
from perturbations import j2_acceleration
from perturbations.j2 import raan_drift_rate, argp_drift_rate
from hohmann import hohmann_transfer, bielliptic_transfer, print_transfer_report, plot_transfer
from tle_parser import parse_tle, propagate_tle, print_tle_report, EXAMPLE_TLES, SGP4_AVAILABLE
from ground_track import plot_ground_track
from export import export_to_csv, export_tle_propagation
from visualisation import plot_orbit_3d, plot_perturbation_comparison, plot_orbital_elements

# ── Default mission: ISS-like LEO orbit ───────────────────────────────────────
MISSION = {
    "a":        R_EARTH + 408e3,      # Semi-major axis  [m]  (408 km altitude)
    "e":        0.0001,               # Eccentricity     (near-circular)
    "i":        np.radians(51.6),     # Inclination      [rad]
    "raan":     np.radians(0.0),      # RAAN Ω           [rad]
    "argp":     np.radians(0.0),      # Arg. perigee ω   [rad]
    "nu":       np.radians(0.0),      # True anomaly ν   [rad]
    "n_orbits": 5,                    # Simulation duration
}

# Hohmann: LEO → MEO (GPS altitude)
HOHMANN_R1 = R_EARTH + 400e3        # Initial orbit [m]
HOHMANN_R2 = R_EARTH + 20200e3      # GPS orbit     [m]


def section(title: str) -> None:
    print(f"\n{'═'*56}")
    print(f"  {title}")
    print(f"{'═'*56}")


def run_perturbation_analysis() -> tuple[dict, dict]:
    """
    Propagate the reference orbit with and without perturbations and
    report conservation law accuracy and J2 drift predictions.

    Returns:
        result_2body, result_perturbed
    """
    section("1. Perturbation Analysis")

    a, e, i = MISSION["a"], MISSION["e"], MISSION["i"]
    n_orbits = MISSION["n_orbits"]

    # Analytical J2 drift predictions
    dOmega_dt = raan_drift_rate(a, e, i)
    domega_dt = argp_drift_rate(a, e, i)
    T = 2 * np.pi * np.sqrt(a**3 / MU)
    t_total = n_orbits * T

    print(f"  Orbit : {(a - R_EARTH)/1e3:.0f} km alt, e={e:.4f}, i={np.degrees(i):.1f}°")
    print(f"  Period: {T/60:.2f} min  over {n_orbits} orbits ({t_total/3600:.2f} h)")
    print(f"\n  J2 analytical predictions:")
    print(f"    RAAN drift  : {np.degrees(dOmega_dt)*86400:.4f} deg/day")
    print(f"    Argp drift  : {np.degrees(domega_dt)*86400:.4f} deg/day")
    print(f"    Over {n_orbits} orbits: ΔΩ = {np.degrees(dOmega_dt*t_total):.4f}°")

    # Two-body propagation (no perturbations)
    cfg_2body = PropagatorConfig(use_j2=False, use_drag=False, use_third_body=False)
    prop_2body = OrbitPropagator(cfg_2body)
    print(f"\n  [Two-body]")
    result_2body = prop_2body.propagate_from_elements(**MISSION)
    print_propagation_report(result_2body)

    # Fully perturbed propagation
    cfg_full = PropagatorConfig(use_j2=True, use_drag=True, use_third_body=True,
                                area_mass_ratio=0.01)
    prop_full = OrbitPropagator(cfg_full)
    print(f"\n  [Perturbed  J2 + Drag + Moon]")
    result_full = prop_full.propagate_from_elements(**MISSION)
    print_propagation_report(result_full)

    # Numerical RAAN drift (from start to end of simulation)
    from orbital_elements import eci_to_oe
    oe_0 = eci_to_oe(result_full["states"][0, :3], result_full["states"][0, 3:])
    oe_f = eci_to_oe(result_full["states"][-1, :3], result_full["states"][-1, 3:])
    # Wrap to [-180, +180] to handle the 0/2π boundary crossing
    draan_raw = oe_f["raan"] - oe_0["raan"]
    draan_num = np.degrees(((draan_raw + np.pi) % (2 * np.pi)) - np.pi)

    print(f"\n  Numerical RAAN drift over {n_orbits} orbits : {draan_num:.4f}°")

    return result_2body, result_full


def run_hohmann_analysis() -> None:
    """Compute and display the Hohmann and bi-elliptic transfer budgets."""
    section("2. Hohmann Transfer — LEO → GPS Orbit")

    hoh = hohmann_transfer(HOHMANN_R1, HOHMANN_R2)
    print_transfer_report(hoh, isp=320.0)

    # Compare with bi-elliptic (intermediate at 3× GPS radius)
    r_bi = HOHMANN_R2 * 3.0
    bi   = bielliptic_transfer(HOHMANN_R1, r_bi, HOHMANN_R2)
    section("2b. Bi-elliptic Transfer (intermediate apoapsis)")
    print_transfer_report(bi, isp=320.0)

    ratio = HOHMANN_R2 / HOHMANN_R1
    print(f"\n  Radius ratio r₂/r₁ = {ratio:.2f}")
    print(f"  (Bi-elliptic advantageous when ratio > 11.94 — here {'yes' if ratio > 11.94 else 'no'})")

    plot_transfer(hoh, save_path="hohmann.png")


def run_tle_propagation() -> dict | None:
    """Parse the ISS TLE and propagate for 3 orbits using SGP4."""
    section("3. TLE / SGP4 Propagation — ISS")

    if not SGP4_AVAILABLE:
        print("  sgp4 not installed — skipping.  Run: pip install sgp4")
        return None

    name, l1, l2 = EXAMPLE_TLES["ISS"]
    tle = parse_tle(name, l1, l2)
    print_tle_report(tle)

    # Propagate for 3 ISS orbital periods (~276 min)
    T_iss   = 24 * 3600 / tle.mean_motion / 60   # Period [s]
    duration = 3 * T_iss
    print(f"\n  Propagating for {duration/60:.1f} min ({3} orbits)…")

    tle_result = propagate_tle(tle, duration, dt_s=30.0)
    n_valid = np.sum(~np.isnan(tle_result["r_eci"][:, 0]))
    print(f"  Valid states: {n_valid:,} / {len(tle_result['t']):,}")

    return tle_result


def main() -> None:
    """
    Top-level entry point.  Runs all simulation scenarios sequentially.
    """
    print(__doc__)

    # ── 1. Perturbation analysis & visualisation ───────────────────────────────
    result_2body, result_perturbed = run_perturbation_analysis()

    plot_orbit_3d(result_perturbed, save_path="orbit_3d.png")
    plot_perturbation_comparison(result_2body, result_perturbed,
                                 save_path="perturbation_comparison.png")
    plot_orbital_elements(result_perturbed, save_path="orbital_elements.png")

    # Ground track of perturbed orbit
    section("Ground Track — Perturbed ISS-like orbit")
    r_eci = result_perturbed["states"][:, :3]
    t     = result_perturbed["t"]
    plot_ground_track(r_eci, t, sat_name="ISS-like LEO (perturbed)",
                      save_path="ground_track.png")

    # ── 2. Hohmann transfer ────────────────────────────────────────────────────
    run_hohmann_analysis()

    # ── 3. TLE / SGP4 propagation ─────────────────────────────────────────────
    tle_result = run_tle_propagation()

    if tle_result is not None:
        # Filter valid points for ground track
        valid = ~np.isnan(tle_result["r_eci"][:, 0])
        r_tle = tle_result["r_eci"][valid] * 1e3   # km → m
        t_tle = tle_result["t"][valid]
        plot_ground_track(r_tle, t_tle, sat_name="ISS (SGP4)",
                          save_path="ground_track_tle.png")

    # ── 4. CSV export ─────────────────────────────────────────────────────────
    section("4. CSV Export")
    export_to_csv(result_perturbed, path="simulation.csv")
    if tle_result is not None:
        export_tle_propagation(tle_result, path="tle_propagation.csv")

    section("Complete — all outputs saved")
    outputs = [
        "orbit_3d.png", "perturbation_comparison.png",
        "orbital_elements.png", "ground_track.png",
        "hohmann.png", "ground_track_tle.png",
        "simulation.csv", "tle_propagation.csv",
    ]
    for f in outputs:
        p = Path(f)
        if p.exists():
            print(f"  ✓  {f}  ({p.stat().st_size / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
