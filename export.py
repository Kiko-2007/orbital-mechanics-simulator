"""
Simulation Data Export
========================
Writes propagation results to CSV for downstream analysis in Excel,
MATLAB, pandas, or any scientific computing environment.

CSV schema (one row per time step):
    t_s, x_m, y_m, z_m, vx_ms, vy_ms, vz_ms,
    altitude_km, latitude_deg, longitude_deg, speed_ms,
    a_km, e, i_deg, raan_deg, argp_deg, nu_deg
"""

import csv
import numpy as np
from pathlib import Path

from ground_track import eci_to_lla
from orbital_elements import elements_time_series


def export_to_csv(result: dict, path: str = "simulation.csv") -> Path:
    """
    Export a propagation result dictionary to CSV.

    Args:
        result: Output from OrbitPropagator.propagate_from_elements()
        path:   Output file path

    Returns:
        Path object of the written file
    """
    t      = result["t"]
    states = result["states"]      # (N, 6)
    r_eci  = states[:, :3]         # [m]

    lat, lon, alt = eci_to_lla(r_eci, t)

    # Orbital elements at each step
    oe = elements_time_series(states)

    speed = np.linalg.norm(states[:, 3:], axis=1)

    out_path = Path(path)
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)

        writer.writerow([
            "t_s",
            "x_m", "y_m", "z_m",
            "vx_ms", "vy_ms", "vz_ms",
            "altitude_km", "latitude_deg", "longitude_deg", "speed_ms",
            "sma_km", "eccentricity", "inclination_deg",
            "raan_deg", "argp_deg", "true_anomaly_deg",
        ])

        for k in range(len(t)):
            writer.writerow([
                f"{t[k]:.3f}",
                f"{states[k, 0]:.3f}", f"{states[k, 1]:.3f}", f"{states[k, 2]:.3f}",
                f"{states[k, 3]:.6f}", f"{states[k, 4]:.6f}", f"{states[k, 5]:.6f}",
                f"{alt[k]/1e3:.4f}",
                f"{lat[k]:.6f}",
                f"{lon[k]:.6f}",
                f"{speed[k]:.4f}",
                f"{oe['a'][k]/1e3:.4f}",
                f"{oe['e'][k]:.8f}",
                f"{np.degrees(oe['i'][k]):.6f}",
                f"{np.degrees(oe['raan'][k]):.6f}",
                f"{np.degrees(oe['argp'][k]):.6f}",
                f"{np.degrees(oe['nu'][k]):.6f}",
            ])

    print(f"  Exported {len(t):,} rows → {out_path}  ({out_path.stat().st_size / 1024:.1f} kB)")
    return out_path


def export_tle_propagation(tle_result: dict, path: str = "tle_propagation.csv") -> Path:
    """
    Export SGP4 TLE propagation to CSV.

    Note: SGP4 returns positions in km; this function preserves km units.

    Args:
        tle_result: Output from propagate_tle()
        path:       Output file path

    Returns:
        Path object
    """
    t     = tle_result["t"]
    r_eci = tle_result["r_eci"]    # [km]
    v_eci = tle_result["v_eci"]    # [km/s]

    # Convert km → m for geodetic calculation
    lat, lon, alt = eci_to_lla(r_eci * 1e3, t)
    speed_kms = np.linalg.norm(v_eci, axis=1)

    out_path = Path(path)
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "t_s",
            "x_km", "y_km", "z_km",
            "vx_kms", "vy_kms", "vz_kms",
            "altitude_km", "latitude_deg", "longitude_deg", "speed_kms",
        ])

        for k in range(len(t)):
            if np.any(np.isnan(r_eci[k])):
                continue
            writer.writerow([
                f"{t[k]:.1f}",
                f"{r_eci[k, 0]:.4f}", f"{r_eci[k, 1]:.4f}", f"{r_eci[k, 2]:.4f}",
                f"{v_eci[k, 0]:.6f}", f"{v_eci[k, 1]:.6f}", f"{v_eci[k, 2]:.6f}",
                f"{alt[k]/1e3:.4f}",
                f"{lat[k]:.6f}",
                f"{lon[k]:.6f}",
                f"{speed_kms[k]:.6f}",
            ])

    print(f"  TLE data exported → {out_path}  ({out_path.stat().st_size / 1024:.1f} kB)")
    return out_path
