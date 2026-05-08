"""
Hohmann Transfer Orbit Calculator
===================================
Computes the two-impulse Hohmann transfer between coplanar circular orbits,
the bi-elliptic transfer (advantageous when r_target/r_initial > 11.94),
and propellant budget via the Tsiolkovsky rocket equation.

Theory:
    The Hohmann transfer minimises total Δv for coplanar circular-to-circular
    transfers when the radius ratio < 11.94.  Beyond this ratio, the
    bi-elliptic transfer with an intermediate apoapsis becomes more efficient.

Reference:
    Bate, Mueller & White (1971), §6.3–6.4
    Chobotov (2002), Orbital Mechanics, §4.4
    Hohmann, W. (1925), Die Erreichbarkeit der Himmelskörper
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch
from matplotlib.collections import LineCollection

from constants import MU, R_EARTH


def hohmann_transfer(r1: float, r2: float) -> dict:
    """
    Compute a two-impulse Hohmann transfer between circular coplanar orbits.

    Δv₁ is applied at perigee of the transfer ellipse (at r1).
    Δv₂ is applied at apogee  of the transfer ellipse (at r2).

        Δv₁ = v_transfer_perigee − v_circular_1
        Δv₂ = v_circular_2       − v_transfer_apogee

    Args:
        r1: Initial circular orbit radius from Earth centre [m]
        r2: Target  circular orbit radius from Earth centre [m]

    Returns:
        Dictionary with all transfer parameters and Δv budget.
    """
    if r1 <= 0 or r2 <= 0:
        raise ValueError("Orbit radii must be positive.")

    a_t   = (r1 + r2) / 2.0            # Transfer ellipse semi-major axis
    T_t   = np.pi * np.sqrt(a_t**3 / MU)  # Transfer time (half period)

    v1    = np.sqrt(MU / r1)           # Circular speed at r1
    v2    = np.sqrt(MU / r2)           # Circular speed at r2

    # Vis-viva at perigee and apogee of the transfer ellipse
    v_tp  = np.sqrt(MU * (2.0 / r1 - 1.0 / a_t))
    v_ta  = np.sqrt(MU * (2.0 / r2 - 1.0 / a_t))

    dv1   = abs(v_tp - v1)
    dv2   = abs(v2  - v_ta)
    dv_total = dv1 + dv2

    return {
        "r1":       r1,
        "r2":       r2,
        "a_t":      a_t,
        "e_t":      abs(r2 - r1) / (r1 + r2),
        "T_t":      T_t,
        "v1":       v1,
        "v2":       v2,
        "v_tp":     v_tp,
        "v_ta":     v_ta,
        "dv1":      dv1,
        "dv2":      dv2,
        "dv_total": dv_total,
        "type":     "hohmann",
    }


def bielliptic_transfer(r1: float, rb: float, r2: float) -> dict:
    """
    Bi-elliptic transfer: three burns via an intermediate radius rb > max(r1,r2).

    Burn 1 at r1:  raise apoapsis to rb
    Burn 2 at rb:  lower/raise periapsis to r2
    Burn 3 at r2:  circularise

    More efficient than Hohmann when r2/r1 > 11.94 and rb is chosen well.

    Args:
        r1: Initial orbit radius [m]
        rb: Bi-elliptic intermediate apoapsis radius [m]  (must be > max(r1,r2))
        r2: Target orbit radius [m]

    Returns:
        Dictionary with all transfer parameters and Δv budget.
    """
    a1 = (r1 + rb) / 2.0              # First transfer ellipse
    a2 = (rb + r2) / 2.0              # Second transfer ellipse
    T_t = np.pi * (np.sqrt(a1**3 / MU) + np.sqrt(a2**3 / MU))  # Total transfer time

    v_c1 = np.sqrt(MU / r1)
    v_c2 = np.sqrt(MU / r2)

    v1p  = np.sqrt(MU * (2.0 / r1 - 1.0 / a1))  # Speed at r1 on ellipse 1
    v1a  = np.sqrt(MU * (2.0 / rb - 1.0 / a1))  # Speed at rb on ellipse 1
    v2p  = np.sqrt(MU * (2.0 / rb - 1.0 / a2))  # Speed at rb on ellipse 2
    v2a  = np.sqrt(MU * (2.0 / r2 - 1.0 / a2))  # Speed at r2 on ellipse 2

    dv1 = abs(v1p - v_c1)
    dv2 = abs(v2p - v1a)
    dv3 = abs(v_c2 - v2a)

    return {
        "r1":       r1,
        "rb":       rb,
        "r2":       r2,
        "a1":       a1,
        "a2":       a2,
        "T_t":      T_t,
        "dv1":      dv1,
        "dv2":      dv2,
        "dv3":      dv3,
        "dv_total": dv1 + dv2 + dv3,
        "type":     "bi-elliptic",
    }


def propellant_mass_fraction(dv_total: float, isp: float,
                              g0: float = 9.80665) -> dict:
    """
    Tsiolkovsky rocket equation: compute mass ratio and propellant fraction.

        Δm / m0 = 1 − exp(−Δv / (Isp · g0))

    Args:
        dv_total: Total Δv [m s⁻¹]
        isp:      Specific impulse [s]  (e.g. 320 s for bipropellant)
        g0:       Standard gravity [m s⁻²]

    Returns:
        Dictionary with mass ratio, propellant fraction, and exhaust velocity.
    """
    v_e   = isp * g0                   # Effective exhaust velocity [m/s]
    mf    = np.exp(-dv_total / v_e)    # Mass ratio m_final / m_initial
    frac  = 1.0 - mf                   # Propellant mass fraction

    return {
        "isp":                 isp,
        "exhaust_velocity":    v_e,
        "dv":                  dv_total,
        "mass_ratio":          mf,
        "propellant_fraction": frac,
    }


def print_transfer_report(result: dict, isp: float = 320.0) -> None:
    """Print a formatted Δv budget and propellant report."""
    print("=" * 52)
    print(f"  Transfer type    : {result['type'].title()}")
    print(f"  Initial radius   : {result['r1']/1e3:>10,.1f} km")
    print(f"  Target  radius   : {result['r2']/1e3:>10,.1f} km")
    if result["type"] == "hohmann":
        print(f"  Transfer SMA     : {result['a_t']/1e3:>10,.1f} km")
        print(f"  Transfer e       : {result['e_t']:>10.4f}")
        print(f"  Transfer time    : {result['T_t']/60:>10.2f} min")
        print(f"  Initial circ. v  : {result['v1']:>10.1f} m/s")
        print(f"  Target  circ. v  : {result['v2']:>10.1f} m/s")
        print(f"  Δv₁              : {result['dv1']:>10.1f} m/s")
        print(f"  Δv₂              : {result['dv2']:>10.1f} m/s")
    else:
        print(f"  Intermediate r   : {result['rb']/1e3:>10,.1f} km")
        print(f"  Transfer time    : {result['T_t']/60:>10.2f} min")
        print(f"  Δv₁              : {result['dv1']:>10.1f} m/s")
        print(f"  Δv₂              : {result['dv2']:>10.1f} m/s")
        print(f"  Δv₃              : {result['dv3']:>10.1f} m/s")
    print(f"  Δv total         : {result['dv_total']:>10.1f} m/s")
    propellant = propellant_mass_fraction(result["dv_total"], isp)
    print(f"  Propellant frac  : {propellant['propellant_fraction']*100:>9.1f} %  (Isp={isp} s)")
    print("=" * 52)


def plot_transfer(result: dict, save_path: str = "hohmann.png") -> None:
    """
    Visualise the Hohmann transfer geometry with Δv annotations.

    Args:
        result:    Output from hohmann_transfer()
        save_path: Output PNG path
    """
    BG = "#0d0d1a"
    fig, ax = plt.subplots(figsize=(9, 9))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    r1, r2 = result["r1"] / 1e3, result["r2"] / 1e3

    # Earth
    earth = plt.Circle((0, 0), R_EARTH / 1e3, color="#1a6bb5", zorder=5)
    atmo  = plt.Circle((0, 0), (R_EARTH + 100e3) / 1e3, color="#55aaff", alpha=0.10, zorder=4)
    ax.add_patch(earth)
    ax.add_patch(atmo)

    theta = np.linspace(0, 2 * np.pi, 500)

    # Initial circular orbit
    ax.plot(r1 * np.cos(theta), r1 * np.sin(theta),
            color="#00aaff", lw=1.5, label=f"Initial orbit  ({(r1 - R_EARTH/1e3):.0f} km alt)", zorder=3)

    # Target circular orbit
    ax.plot(r2 * np.cos(theta), r2 * np.sin(theta),
            color="#ff9900", lw=1.5, label=f"Target orbit   ({(r2 - R_EARTH/1e3):.0f} km alt)", zorder=3)

    # Transfer ellipse (only the arc from perigee to apogee, 0 to π)
    a_t_km = result["a_t"] / 1e3
    e_t    = result["e_t"]
    b_t    = a_t_km * np.sqrt(1 - e_t**2)
    c_t    = a_t_km * e_t                  # Focus offset
    th_t   = np.linspace(np.pi, 2 * np.pi, 300)   # Upper half in standard ellipse coords
    x_ell  = a_t_km * np.cos(th_t) + c_t  # Shift so perigee is at +x
    y_ell  = b_t * np.sin(th_t)
    ax.plot(x_ell, y_ell, color="#00ff88", lw=2.0, linestyle="--",
            label="Transfer ellipse", zorder=3)

    # Δv arrows
    arrow_kw = dict(arrowstyle="-|>", mutation_scale=18, lw=2)

    dv1_frac = result["dv1"] / result["v1"]
    ax.annotate("", xy=(r1 * 1.0, dv1_frac * 400), xytext=(r1, 0),
                arrowprops=dict(color="#ff4444", **arrow_kw))
    ax.text(r1 + 200, dv1_frac * 200,
            f"Δv₁ = {result['dv1']:.1f} m/s", color="#ff4444", fontsize=9)

    ax.annotate("", xy=(-r2, result["dv2"] / result["v2"] * 400),
                xytext=(-r2, 0),
                arrowprops=dict(color="#ff4444", **arrow_kw))
    ax.text(-r2 + 150, result["dv2"] / result["v2"] * 200,
            f"Δv₂ = {result['dv2']:.1f} m/s", color="#ff4444", fontsize=9)

    # Perigee / apogee dots
    ax.plot(r1, 0, "o", color="#00ff88", ms=9, zorder=10)
    ax.plot(-r2, 0, "o", color="#00ff88", ms=9, zorder=10)

    lim = r2 * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x  [km]", color="white")
    ax.set_ylabel("y  [km]", color="white")
    ax.set_title("Hohmann Transfer Orbit", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333344")

    summary = (
        f"Δv₁     = {result['dv1']:.1f} m/s\n"
        f"Δv₂     = {result['dv2']:.1f} m/s\n"
        f"Δv_tot  = {result['dv_total']:.1f} m/s\n"
        f"TOF     = {result['T_t']/60:.1f} min"
    )
    ax.text(0.02, 0.98, summary, transform=ax.transAxes,
            fontsize=9, color="white", va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a2e", alpha=0.85, edgecolor="#334"))

    ax.legend(loc="lower right", fontsize=9, facecolor="#1a1a2e",
              labelcolor="white", edgecolor="#334")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Hohmann plot saved → {save_path}")
    plt.show()
