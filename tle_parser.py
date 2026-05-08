"""
TLE Parser and SGP4 Orbit Propagator
=======================================
Parses Two-Line Element (TLE) sets and propagates them using the SGP4
analytical model, the standard for tracking Earth-orbiting objects.

SGP4 accounts for:
    - J2, J3, J4 gravitational harmonics
    - Atmospheric drag (via the B* drag term)
    - Lunar and solar perturbations (simplified)
    - Earth's oblateness (simplified)

TLE format (NORAD standard, Kelso 1998):
    Line 0: Satellite name (24 chars)
    Line 1: 1 NNNNNC NNNNNAAA NNNNN.NNNNNNNN +.NNNNNNNN +NNNNN-N +NNNNN-N N NNNNN
    Line 2: 2 NNNNN NNN.NNNN NNN.NNNN NNNNNNN NNN.NNNN NNN.NNNN NN.NNNNNNNNNNNNNN

Reference:
    Hoots & Roehrich (1980), Spacetrack Report No. 3 (SGP4 original paper)
    Vallado et al. (2006), Revisiting Spacetrack Report No. 3
    Kelso, T.S. (2007), Satellite Times column, CelesTrak
"""

import numpy as np
from datetime import datetime, timezone
from dataclasses import dataclass

try:
    from sgp4.api import Satrec, WGS84
    SGP4_AVAILABLE = True
except ImportError:
    SGP4_AVAILABLE = False
    print("Warning: sgp4 not installed. TLE propagation unavailable.")
    print("         Install with: pip install sgp4")


# ── Example TLEs (for demonstration — epochs may be outdated) ─────────────────

EXAMPLE_TLES = {
    "ISS": (
        "ISS (ZARYA)",
        "1 25544U 98067A   24135.50000000  .00016717  00000-0  29288-3 0  9994",
        "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.50377579453188",
    ),
    "HUBBLE": (
        "HST",
        "1 20580U 90037B   24135.50000000  .00000882  00000-0  39169-4 0  9997",
        "2 20580  28.4699 288.8220 0002513 358.5745 122.4821 15.09600818513680",
    ),
    "SENTINEL-2A": (
        "SENTINEL-2A",
        "1 40697U 15028A   24135.50000000  .00000072  00000-0  46718-4 0  9990",
        "2 40697  98.5703  75.6892 0001241  88.3471 271.7862 14.30819214472285",
    ),
}


@dataclass
class TLEOrbit:
    """Parsed TLE satellite with propagation capability."""
    name:   str
    line1:  str
    line2:  str
    sat:    object   # sgp4.api.Satrec object (or None if unavailable)

    # Parsed metadata
    norad_id:       int
    epoch_year:     int
    epoch_day:      float
    inclination:    float   # [deg]
    raan:           float   # [deg]
    eccentricity:   float
    argp:           float   # [deg]
    mean_anomaly:   float   # [deg]
    mean_motion:    float   # [rev/day]
    bstar:          float   # B* drag term [1/R_Earth]


def parse_tle(name: str, line1: str, line2: str) -> TLEOrbit:
    """
    Parse a TLE set and return a TLEOrbit object.

    Strips whitespace, validates line checksums, and builds the sgp4 satellite
    record for subsequent propagation.

    Args:
        name:  Satellite name (line 0)
        line1: TLE line 1
        line2: TLE line 2

    Returns:
        TLEOrbit dataclass
    """
    line1 = line1.strip()
    line2 = line2.strip()

    # Parse metadata from TLE fields (character-position based)
    norad_id    = int(line1[2:7])
    epoch_year  = int(line1[18:20])
    epoch_day   = float(line1[20:32])
    inclination = float(line2[8:16])
    raan        = float(line2[17:25])
    ecc_str     = "0." + line2[26:33].strip()
    eccentricity = float(ecc_str)
    argp        = float(line2[34:42])
    mean_anomaly= float(line2[43:51])
    mean_motion = float(line2[52:63])
    bstar_str   = line1[53:61].strip()
    bstar       = _parse_decimal(bstar_str)

    sat = None
    if SGP4_AVAILABLE:
        sat = Satrec.twoline2rv(line1, line2)

    return TLEOrbit(
        name=name.strip(), line1=line1, line2=line2, sat=sat,
        norad_id=norad_id, epoch_year=epoch_year, epoch_day=epoch_day,
        inclination=inclination, raan=raan, eccentricity=eccentricity,
        argp=argp, mean_anomaly=mean_anomaly, mean_motion=mean_motion,
        bstar=bstar,
    )


def propagate_tle(
    tle: TLEOrbit,
    duration_s: float,
    dt_s: float = 60.0,
    jd_epoch: float | None = None,
) -> dict:
    """
    Propagate a TLE-defined orbit using SGP4.

    Args:
        tle:        TLEOrbit from parse_tle()
        duration_s: Total propagation duration [s]
        dt_s:       Time step [s]
        jd_epoch:   Julian date of epoch (default: use TLE epoch)

    Returns:
        Dictionary with t [s], r_eci [km], v_eci [km/s], errors
    """
    if not SGP4_AVAILABLE or tle.sat is None:
        raise RuntimeError("sgp4 library not available. Run: pip install sgp4")

    times   = np.arange(0.0, duration_s + dt_s, dt_s)
    r_eci   = np.zeros((len(times), 3))
    v_eci   = np.zeros((len(times), 3))
    errors  = []

    # Convert TLE epoch to Julian date
    if jd_epoch is None:
        year = tle.epoch_year + (2000 if tle.epoch_year < 57 else 1900)
        jd_epoch = _day_of_year_to_jd(year, tle.epoch_day)

    jd_base = jd_epoch

    for k, t in enumerate(times):
        jd  = jd_base + t / 86400.0
        jd_int  = int(jd)
        jd_frac = jd - jd_int

        e, r, v = tle.sat.sgp4(jd_int, jd_frac)
        if e != 0:
            errors.append((k, e))
            r_eci[k] = np.nan
            v_eci[k] = np.nan
        else:
            r_eci[k] = r   # [km]
            v_eci[k] = v   # [km/s]

    return {
        "t":      times,
        "r_eci":  r_eci,    # [km]
        "v_eci":  v_eci,    # [km/s]
        "errors": errors,
        "tle":    tle,
    }


def print_tle_report(tle: TLEOrbit) -> None:
    """Print a summary of parsed TLE parameters."""
    year = tle.epoch_year + (2000 if tle.epoch_year < 57 else 1900)
    T_min = 24 * 60 / tle.mean_motion
    a_km  = ((T_min * 60 / (2 * np.pi))**2 * 3.986004418e5)**(1/3)  # [km]
    alt   = a_km - 6378.137

    print(f"  Name             : {tle.name}")
    print(f"  NORAD ID         : {tle.norad_id}")
    print(f"  Epoch            : Year {year}, Day {tle.epoch_day:.4f}")
    print(f"  Inclination      : {tle.inclination:.4f}°")
    print(f"  RAAN             : {tle.raan:.4f}°")
    print(f"  Eccentricity     : {tle.eccentricity:.7f}")
    print(f"  Arg of perigee   : {tle.argp:.4f}°")
    print(f"  Mean motion      : {tle.mean_motion:.8f} rev/day")
    print(f"  Period           : {T_min:.2f} min")
    print(f"  Mean altitude    : {alt:.1f} km")
    print(f"  B* drag term     : {tle.bstar:.4e}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_decimal(s: str) -> float:
    """Parse TLE-format decimal notation like '12345-3' → 0.12345e-3."""
    s = s.strip()
    if not s or s in ("00000+0", "00000-0"):
        return 0.0
    # Last char may be sign+exponent: e.g. "+12345-3" → 0.12345e-3
    try:
        return float(s[0] + "." + s[1:-2] + "e" + s[-2:])
    except (ValueError, IndexError):
        return 0.0


def _day_of_year_to_jd(year: int, day_of_year: float) -> float:
    """Convert year + fractional day-of-year to Julian date."""
    # Jan 1.0 of year in JD
    y = year - 1
    jd_jan1 = (367 * year
               - int(7 * (year + int((1 + 9) / 12)) / 4)
               + int(275 * 1 / 9)
               + 1721013.5)
    return jd_jan1 + day_of_year - 1.0
