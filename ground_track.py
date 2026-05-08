"""
Ground Track Visualisation
============================
Converts ECI positions to geodetic latitude/longitude and plots the satellite
ground track on a world map using Cartopy (Natural Earth background).

Coordinate transformations:
    ECI → ECEF : rotate about z-axis by Greenwich Apparent Sidereal Time (GAST)
                 GAST ≈ ω_E · t  (simplified, ignores precession/nutation)
    ECEF → Geodetic : WGS-84 iterative algorithm (Bowring 1985)

Reference:
    Bate, Mueller & White (1971), §2.6
    Vallado (2013), §3.7, Algorithm 12
    Bowring (1985), The Geodesic Line and the Normal Section
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from constants import R_EARTH, OMEGA_E

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False


def eci_to_ecef(r_eci: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Convert ECI position array to ECEF by rotating about z-axis.

    GAST ≈ ω_E · t  (neglects Earth's polar motion and UT1–UTC difference)

    Args:
        r_eci: (N, 3) array of ECI positions [m]
        t:     (N,) array of times [s]

    Returns:
        (N, 3) ECEF positions [m]
    """
    theta = OMEGA_E * t        # GAST at each time step [rad]
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    r_ecef = np.empty_like(r_eci)
    r_ecef[:, 0] =  cos_t * r_eci[:, 0] + sin_t * r_eci[:, 1]
    r_ecef[:, 1] = -sin_t * r_eci[:, 0] + cos_t * r_eci[:, 1]
    r_ecef[:, 2] =  r_eci[:, 2]

    return r_ecef


def ecef_to_geodetic(r_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert ECEF Cartesian to geodetic latitude, longitude, altitude.

    Uses the closed-form Bowring (1985) iterative solution for the WGS-84
    ellipsoid.  Converges to millimetre accuracy in 2–3 iterations.

    Args:
        r_ecef: (N, 3) ECEF positions [m]

    Returns:
        lat:  Geodetic latitude  [deg]  −90 to +90
        lon:  Longitude          [deg]  −180 to +180
        alt:  Altitude above WGS-84 ellipsoid [m]
    """
    f   = 1.0 / 298.257223563          # WGS-84 flattening
    e2  = 2 * f - f**2                 # First eccentricity squared
    a   = R_EARTH                      # WGS-84 semi-major axis [m]

    x, y, z = r_ecef[:, 0], r_ecef[:, 1], r_ecef[:, 2]

    lon = np.degrees(np.arctan2(y, x))
    p   = np.sqrt(x**2 + y**2)        # Distance from z-axis

    # Initial estimate (spherical)
    lat = np.arctan2(z, p * (1 - e2))

    for _ in range(5):
        sin_lat = np.sin(lat)
        N   = a / np.sqrt(1.0 - e2 * sin_lat**2)   # Prime vertical radius
        lat = np.arctan2(z + e2 * N * sin_lat, p)

    sin_lat = np.sin(lat)
    N   = a / np.sqrt(1.0 - e2 * sin_lat**2)
    alt = p / np.cos(lat) - N

    return np.degrees(lat), lon, alt


def eci_to_lla(r_eci: np.ndarray, t: np.ndarray) -> tuple:
    """
    Full pipeline: ECI → ECEF → geodetic (lat, lon, alt).

    Args:
        r_eci: (N, 3) ECI positions [m]
        t:     (N,) times [s]

    Returns:
        lat [deg], lon [deg], alt [m]
    """
    r_ecef = eci_to_ecef(r_eci, t)
    return ecef_to_geodetic(r_ecef)


def _segment_by_antimeridian(lon: np.ndarray, lat: np.ndarray) -> list:
    """
    Split the ground track at the antimeridian (±180°) to prevent
    Matplotlib from drawing lines that wrap around the map.

    Returns a list of (lat_seg, lon_seg) segment arrays.
    """
    segments = []
    cut_indices = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    starts = np.concatenate([[0], cut_indices])
    ends   = np.concatenate([cut_indices, [len(lon)]])

    for s, e in zip(starts, ends):
        if e - s > 1:
            segments.append((lat[s:e], lon[s:e]))

    return segments


def plot_ground_track(
    r_eci: np.ndarray,
    t: np.ndarray,
    sat_name: str = "Satellite",
    save_path: str = "ground_track.png",
    mark_interval_min: float = 10.0,
) -> None:
    """
    Plot the satellite ground track on a world map.

    Uses Cartopy with a Natural Earth background if available;
    falls back to a plain lat/lon Matplotlib scatter plot.

    Args:
        r_eci:             (N, 3) ECI positions [m]
        t:                 (N,) times [s]
        sat_name:          Label for the plot title
        save_path:         Output PNG path
        mark_interval_min: Interval in minutes to place time markers
    """
    lat, lon, alt = eci_to_lla(r_eci, t)
    alt_km = alt / 1e3

    if CARTOPY_AVAILABLE:
        _plot_cartopy(lat, lon, alt_km, t, sat_name, save_path, mark_interval_min)
    else:
        _plot_fallback(lat, lon, alt_km, t, sat_name, save_path, mark_interval_min)


def _plot_cartopy(lat, lon, alt_km, t, sat_name, save_path, mark_interval_min):
    """Cartopy-based world map ground track."""
    BG = "#0d1117"
    fig = plt.figure(figsize=(14, 7))
    fig.patch.set_facecolor(BG)

    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_facecolor("#0a2240")

    # Natural Earth features
    ax.add_feature(cfeature.LAND,   facecolor="#1c2b1c", edgecolor="#333", linewidth=0.3)
    ax.add_feature(cfeature.OCEAN,  facecolor="#0a1a30")
    ax.add_feature(cfeature.COASTLINE, edgecolor="#4a7a4a", linewidth=0.4)
    ax.add_feature(cfeature.BORDERS,   edgecolor="#333",   linewidth=0.2)
    ax.gridlines(color="#2a2a4a", linewidth=0.4, linestyle="--", alpha=0.6,
                 draw_labels=True, x_inline=False, y_inline=False,
                 xlabel_style={"color": "white", "fontsize": 7},
                 ylabel_style={"color": "white", "fontsize": 7})

    # Colour ground track by altitude
    norm   = plt.Normalize(alt_km.min(), alt_km.max())
    cmap   = plt.cm.plasma
    segs   = _segment_by_antimeridian(lon, lat)

    for k, (lat_s, lon_s) in enumerate(segs):
        alt_s = alt_km[np.where(lat == lat_s[0])[0][0]: np.where(lat == lat_s[0])[0][0] + len(lat_s)]
        sc = ax.scatter(lon_s, lat_s, c=alt_s, cmap=cmap, norm=norm,
                        s=1.2, transform=ccrs.PlateCarree(), zorder=4)

    cbar = fig.colorbar(sc, ax=ax, orientation="vertical", pad=0.02, shrink=0.85)
    cbar.set_label("Altitude  [km]", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Time markers every mark_interval_min
    dt_mark = mark_interval_min * 60.0
    t_marks = np.arange(t[0], t[-1], dt_mark)
    for tm in t_marks:
        idx = np.argmin(np.abs(t - tm))
        ax.plot(lon[idx], lat[idx], "o", color="white", ms=4,
                transform=ccrs.PlateCarree(), zorder=6)
        ax.text(lon[idx] + 1, lat[idx] + 1,
                f"{tm/60:.0f} min", color="white", fontsize=6,
                transform=ccrs.PlateCarree(), zorder=7)

    # Mark sub-satellite point at t=0
    ax.plot(lon[0], lat[0], "*", color="#ffff00", ms=10,
            transform=ccrs.PlateCarree(), zorder=8, label="Launch point")

    ax.set_global()
    ax.set_title(f"Ground Track — {sat_name}", color="white", fontsize=13, pad=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Ground track saved → {save_path}  (Cartopy)")
    plt.show()


def _plot_fallback(lat, lon, alt_km, t, sat_name, save_path, mark_interval_min):
    """Simple lat/lon scatter fallback when Cartopy is unavailable."""
    BG = "#0d0d1a"
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("#0a1a30")

    norm = plt.Normalize(alt_km.min(), alt_km.max())
    sc   = ax.scatter(lon, lat, c=alt_km, cmap="plasma", norm=norm, s=0.8)

    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Altitude [km]", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Time markers
    dt_mark = mark_interval_min * 60.0
    t_marks = np.arange(t[0], t[-1], dt_mark)
    for tm in t_marks:
        idx = np.argmin(np.abs(t - tm))
        ax.plot(lon[idx], lat[idx], "o", color="white", ms=4, zorder=5)
        ax.text(lon[idx] + 0.5, lat[idx] + 0.5,
                f"{tm/60:.0f} min", color="white", fontsize=6)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude [°]", color="white")
    ax.set_ylabel("Latitude [°]",  color="white")
    ax.set_title(f"Ground Track — {sat_name}  (Cartopy not installed)",
                 color="white", fontsize=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")
    ax.grid(color="#222233", linewidth=0.5, linestyle="--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Ground track saved → {save_path}  (fallback — install cartopy for world map)")
    plt.show()
