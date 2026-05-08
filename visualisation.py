"""
Orbit Visualisation Module
============================
Produces publication-quality figures comparing perturbed and unperturbed orbits,
plotting orbital element drift, and rendering 3-D trajectory views.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import Axes3D

from constants import R_EARTH
from orbital_elements import elements_time_series
from ground_track import eci_to_lla

BG  = "#0d0d1a"
FG  = "white"
MID = "#333344"


def _apply_dark_theme(ax, title: str = "") -> None:
    ax.set_facecolor(BG)
    if title:
        ax.set_title(title, color=FG, fontsize=11, pad=8)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    for spine in ax.spines.values():
        spine.set_edgecolor(MID)


def plot_orbit_3d(result: dict, save_path: str = "orbit_3d.png") -> None:
    """
    Render a 3-D ECI trajectory with Earth sphere and colour-coded speed.

    Args:
        result:    Propagation result from OrbitPropagator
        save_path: Output PNG path
    """
    states = result["states"]
    x, y, z = states[:, 0] / 1e3, states[:, 1] / 1e3, states[:, 2] / 1e3
    speed   = np.linalg.norm(states[:, 3:], axis=1)

    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor(BG)
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)

    # Earth sphere (wireframe)
    R_km   = R_EARTH / 1e3
    u, v   = np.mgrid[0:2*np.pi:36j, 0:np.pi:18j]
    ex = R_km * np.cos(u) * np.sin(v)
    ey = R_km * np.sin(u) * np.sin(v)
    ez = R_km * np.cos(v)
    ax.plot_surface(ex, ey, ez, color="#1a6bb5", alpha=0.35, linewidth=0)
    ax.plot_wireframe(ex, ey, ez, color="#3377aa", linewidth=0.2, alpha=0.2)

    # Trajectory coloured by speed
    norm = plt.Normalize(speed.min(), speed.max())
    cmap = plt.cm.plasma
    for k in range(len(x) - 1):
        c = cmap(norm(speed[k]))
        ax.plot(x[k:k+2], y[k:k+2], z[k:k+2], color=c, linewidth=0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label("Speed [m/s]", color=FG)
    cbar.ax.yaxis.set_tick_params(color=FG)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=FG)

    ax.set_xlabel("x [km]", color=FG); ax.set_ylabel("y [km]", color=FG)
    ax.set_zlabel("z [km]", color=FG)
    ax.tick_params(colors=FG)
    ax.set_title("3-D Orbit Trajectory (ECI frame)", color=FG, fontsize=12)
    ax.xaxis.pane.set_facecolor(BG); ax.yaxis.pane.set_facecolor(BG)
    ax.zaxis.pane.set_facecolor(BG)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  3-D orbit saved → {save_path}")
    plt.show()


def plot_perturbation_comparison(
    result_2body: dict,
    result_perturbed: dict,
    save_path: str = "perturbation_comparison.png",
) -> None:
    """
    Side-by-side comparison of the unperturbed two-body orbit and the
    fully perturbed orbit, plus orbital element drift over time.

    Args:
        result_2body:    Two-body only propagation result
        result_perturbed: Full perturbation propagation result
        save_path:       Output PNG path
    """
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Perturbation Analysis: Two-Body vs J2 + Drag + Lunar",
                 color=FG, fontsize=14, y=1.01)

    # ── Top row: orbital trajectories (x-y projection) ────────────────────────
    for col, (res, label, colour) in enumerate([
        (result_2body,    "Two-Body  (Keplerian)", "#00aaff"),
        (result_perturbed, "Perturbed  (J2 + Drag + Moon)", "#ff6600"),
    ]):
        ax = axes[0, col]
        _apply_dark_theme(ax, label)
        x_km = res["states"][:, 0] / 1e3
        y_km = res["states"][:, 1] / 1e3
        ax.plot(x_km, y_km, color=colour, lw=0.6, alpha=0.8)
        earth = plt.Circle((0, 0), R_EARTH / 1e3, color="#1a6bb5", zorder=5)
        ax.add_patch(earth)
        ax.set_aspect("equal")
        ax.set_xlabel("x  [km]")
        ax.set_ylabel("y  [km]")

    # ── Top row col 3: altitude comparison ────────────────────────────────────
    ax = axes[0, 2]
    _apply_dark_theme(ax, "Altitude vs Time")
    for res, label, colour in [
        (result_2body,     "Two-body",   "#00aaff"),
        (result_perturbed, "Perturbed",  "#ff6600"),
    ]:
        alt = (np.linalg.norm(res["states"][:, :3], axis=1) - R_EARTH) / 1e3
        t_h = res["t"] / 3600.0
        ax.plot(t_h, alt, color=colour, lw=1.0, label=label)
    ax.set_xlabel("Time  [h]")
    ax.set_ylabel("Altitude  [km]")
    ax.legend(fontsize=8, facecolor="#1a1a2e", labelcolor=FG)

    # ── Bottom row: orbital element drift ─────────────────────────────────────
    oe_2b  = elements_time_series(result_2body["states"])
    oe_per = elements_time_series(result_perturbed["states"])
    t_h    = result_perturbed["t"] / 3600.0
    t_2b_h = result_2body["t"] / 3600.0

    element_panels = [
        ("a",    "Semi-major axis [km]",  1e3, "km"),
        ("e",    "Eccentricity",          1.0, ""),
        ("raan", "RAAN Ω  [deg]",         np.pi / 180, "deg"),
    ]

    for col, (key, ylabel, divisor, unit) in enumerate(element_panels):
        ax = axes[1, col]
        _apply_dark_theme(ax, ylabel)

        scale = 1.0 / divisor if key != "a" else 1e-3
        ax.plot(t_2b_h,  oe_2b[key]  * scale, color="#00aaff", lw=1.0, label="Two-body", alpha=0.8)
        ax.plot(t_h,     oe_per[key] * scale, color="#ff6600", lw=1.0, label="Perturbed")
        ax.set_xlabel("Time  [h]")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, facecolor="#1a1a2e", labelcolor=FG)

    plt.tight_layout(pad=2.0)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Perturbation comparison saved → {save_path}")
    plt.show()


def plot_orbital_elements(result: dict, save_path: str = "orbital_elements.png") -> None:
    """
    Six-panel plot of all classical orbital elements as functions of time.

    Args:
        result:    Propagation result
        save_path: Output PNG path
    """
    oe  = elements_time_series(result["states"])
    t_h = result["t"] / 3600.0

    panels = [
        ("a",    "a  [km]",     1e-3,               ""),
        ("e",    "e  [–]",      1.0,                ""),
        ("i",    "i  [deg]",    180 / np.pi,        ""),
        ("raan", "Ω  [deg]",    180 / np.pi,        "RAAN"),
        ("argp", "ω  [deg]",    180 / np.pi,        "Arg. perigee"),
        ("nu",   "ν  [deg]",    180 / np.pi,        "True anomaly"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Orbital Element Evolution", color=FG, fontsize=13)
    axes_flat = axes.ravel()

    colours = ["#00aaff", "#ff9900", "#00ff88", "#ff4488", "#cc88ff", "#ffff44"]

    for idx, (key, ylabel, scale, _) in enumerate(panels):
        ax = axes_flat[idx]
        _apply_dark_theme(ax, ylabel)
        ax.plot(t_h, oe[key] * scale, color=colours[idx], lw=1.0)
        ax.set_xlabel("Time  [h]")
        ax.set_ylabel(ylabel)

    plt.tight_layout(pad=2.0)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Orbital elements plot saved → {save_path}")
    plt.show()
