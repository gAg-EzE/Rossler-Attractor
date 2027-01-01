"""Analysis of the Rössler attractor (Sprott & Li parametrisation).

Pipeline
    1. Numerical integration (SciPy RK45 vs a hand-written fixed-step RK4)
    2. Poincaré section on the plane x = x_-  (x_- = x-coordinate of the
       singular point S-)
    3. First-return map of the radial distance rho to S- on the section
    4. Detection of periodic orbits (period 1, 2, 4) on the return map
    5. Sensitivity to initial conditions (divergence of two close trajectories)

Parameters follow Sprott & Li (2017):
    a = 0.2 + 0.09 alpha,   b = 0.2 - 0.06 alpha,   c = 5.7 - 1.18 alpha

Usage
    python rossler_analysis.py                 # alpha = 0.86 (attractor D)
    python rossler_analysis.py --alpha 0.5 --out-dir figures --show

Authors: Michelle Meyou, Komlan Gagnon (Master 1 CHPS, Université de Perpignan)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

# Tolerances used to detect periodic orbits on the first-return map.
ORBIT_TOLERANCES = {1: 0.003, 2: 0.09, 4: 0.081}


# --------------------------------------------------------------------------
# 1. Model and numerical integration
# --------------------------------------------------------------------------
def sprott_li_parameters(alpha: float) -> tuple[float, float, float]:
    """Return (a, b, c) of the Rössler system for a given alpha."""
    return 0.2 + 0.09 * alpha, 0.2 - 0.06 * alpha, 5.7 - 1.18 * alpha


def rossler(t, state, a, b, c):
    """Right-hand side of the Rössler system."""
    x, y, z = state
    return [-y - z, x + a * y, b + z * (x - c)]


def runge_kutta_4(f, t_span, y0, args, h=0.01):
    """Fixed-step 4th-order Runge-Kutta, written by hand for comparison."""
    t = np.arange(t_span[0], t_span[1], h)
    y = np.zeros((len(t), len(y0)))
    y[0] = y0
    for i in range(len(t) - 1):
        k1 = np.array(f(t[i], y[i], *args))
        k2 = np.array(f(t[i] + h / 2, y[i] + h * k1 / 2, *args))
        k3 = np.array(f(t[i] + h / 2, y[i] + h * k2 / 2, *args))
        k4 = np.array(f(t[i] + h, y[i] + h * k3, *args))
        y[i + 1] = y[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y


def integrate(a, b, c, y0, t_end=300.0, n_points=30000, transient=0.1):
    """Integrate with RK45 and drop the first `transient` fraction of points.

    Returns the arrays x, y, z of the attractor (transient removed).
    """
    t_eval = np.linspace(0, t_end, n_points)
    sol = solve_ivp(rossler, (0, t_end), y0, args=(a, b, c),
                    t_eval=t_eval, method="RK45")
    start = len(t_eval) // int(round(1 / transient))
    x, y, z = sol.y
    return x[start:], y[start:], z[start:]


def benchmark_integrators(a, b, c, y0, t_end=300.0, n_points=30000):
    """Wall-clock time of SciPy RK45 vs the hand-written RK4."""
    t0 = time.perf_counter()
    solve_ivp(rossler, (0, t_end), y0, args=(a, b, c),
              t_eval=np.linspace(0, t_end, n_points), method="RK45")
    t_rk45 = time.perf_counter() - t0

    t0 = time.perf_counter()
    runge_kutta_4(rossler, (0, t_end), y0, (a, b, c), h=0.01)
    t_rk4 = time.perf_counter() - t0
    return t_rk45, t_rk4


# --------------------------------------------------------------------------
# 2. Poincaré section
# --------------------------------------------------------------------------
def singular_point_minus(a, b, c):
    """Coordinates of the singular point S- (centre of the spiral)."""
    root = np.sqrt(c**2 - 4 * a * b)
    x_m = (c - root) / 2
    return x_m, -(c - root) / (2 * a), (c - root) / (2 * a)


def poincare_section(x, y, z, x_section):
    """Crossings of the plane x = x_section (x increasing).

    Crossing points are obtained by linear interpolation between samples.
    Returns (y_p, minus_z_p, indices); `indices` are the sample indices just
    after each crossing and are used to locate the points in 3D.
    """
    ys, zs, idx = [], [], []
    for i in range(1, len(x)):
        if (x[i] - x_section) > 0 and x[i - 1] < x_section:
            w = (x_section - x[i - 1]) / (x[i] - x[i - 1])
            ys.append(y[i - 1] + w * (y[i] - y[i - 1]))
            zs.append(-(z[i - 1] + w * (z[i] - z[i - 1])))  # plot -z
            idx.append(i)
    return np.array(ys), np.array(zs), idx


# --------------------------------------------------------------------------
# 3-4. First-return map and periodic orbits
# --------------------------------------------------------------------------
def radial_coordinate(section_y, section_z, y_centre, z_centre):
    """Distance of the section points to S-, normalised to [0, 1]."""
    rho = np.hypot(section_y - y_centre, section_z - z_centre)
    return rho / rho.max()


def find_periodic_orbits(rho, period, tol):
    """Indices n such that |rho[n + period] - rho[n]| < tol (duplicates removed)."""
    orbits: list[int] = []
    if len(rho) <= period:
        return orbits
    for i in range(len(rho) - period):
        if abs(rho[i + period] - rho[i]) < tol:
            if not any(abs(rho[i] - rho[j]) < 2 * tol for j in orbits):
                orbits.append(i)
    return orbits


# --------------------------------------------------------------------------
# 5. Sensitivity to initial conditions
# --------------------------------------------------------------------------
def divergence(a, b, c, y0, eps=1e-8, t_end=50.0, n_points=5000):
    """Two trajectories whose initial x differs by `eps`; returns (t, d, ref, pert)."""
    t_eval = np.linspace(0, t_end, n_points)
    y_pert = [y0[0] + eps, y0[1], y0[2]]
    kw = dict(args=(a, b, c), t_eval=t_eval, rtol=1e-12)
    ref = solve_ivp(rossler, (0, t_end), y0, **kw)
    pert = solve_ivp(rossler, (0, t_end), y_pert, **kw)
    dist = np.linalg.norm(ref.y - pert.y, axis=0)
    return ref.t, dist, ref.y, pert.y


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _save(fig, out_dir: Path, name: str):
    path = out_dir / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  saved {path}")


def plot_overview(x, y, z, sec_y, sec_z, centre, rho, orbits, alpha, out_dir):
    x_m, y_m, z_m = centre
    rho_n, rho_n1 = rho[:-1], rho[1:]
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f"Overview - attractor D (alpha = {alpha})",
                 fontsize=16, fontweight="bold")

    ax = fig.add_subplot(221, projection="3d")
    ax.plot(-x, y, -z, "b-", linewidth=0.3, alpha=0.8)
    ax.set_title("3D attractor")
    ax.set_xlabel("-x"); ax.set_ylabel("y"); ax.set_zlabel("-z")

    ax = fig.add_subplot(222)
    ax.scatter(sec_y, sec_z, s=0.5, c="red")
    ax.set_title("Poincaré section ($x = x_-$)")
    ax.set_xlabel("y"); ax.set_ylabel("-z"); ax.axis("equal")

    ax = fig.add_subplot(223)
    ax.plot(rho_n, rho_n1, ".", markersize=1, alpha=0.5)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    if orbits[1]:
        ax.plot(rho[orbits[1]], rho[orbits[1]], "ro", label="P1")
    if orbits[2]:
        ax.plot(rho[orbits[2]], rho[np.array(orbits[2]) + 1], "gs", label="P2")
    ax.set_title("First-return map")
    ax.set_xlabel(r"$\rho_n$"); ax.set_ylabel(r"$\rho_{n+1}$")
    ax.legend()

    ax = fig.add_subplot(224, projection="3d")
    ax.plot(-x, y, -z, "b-", linewidth=0.1, alpha=0.2)
    ax.scatter(-x_m, sec_y, sec_z, c="red", s=1, label="Section")
    ax.scatter(-x_m, y_m, -z_m, c="lime", marker="*", s=100, label="S-")
    ax.set_title("Location of the section")
    ax.legend()

    fig.tight_layout()
    _save(fig, out_dir, f"rossler_overview_alpha_{alpha}.png")


def plot_coloured_attractor(x, y, z, alpha, out_dir):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(-x, y, -z, c=np.linspace(0, 1, len(x)),
                    cmap="viridis", s=0.5, alpha=0.6)
    plt.colorbar(sc, label="Normalised time", pad=0.1)
    ax.set_title(f"Fine structure of the attractor (alpha = {alpha})")
    ax.set_xlabel("-x"); ax.set_ylabel("y"); ax.set_zlabel("-z")
    _save(fig, out_dir, f"rossler_attractor_coloured_alpha_{alpha}.png")


def plot_return_map(rho, alpha, out_dir):
    rho_n, rho_n1 = rho[:-1], rho[1:]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Discrete dynamics: first-return map analysis")

    axes[0, 0].plot(rho_n, rho_n1, "o", markersize=2, alpha=0.5)
    axes[0, 0].set_title("Full return map")
    axes[0, 0].set_xlabel(r"$\rho_n$"); axes[0, 0].set_ylabel(r"$\rho_{n+1}$")

    mask = (rho_n > 0.4) & (rho_n < 0.6)
    axes[0, 1].plot(rho_n[mask], rho_n1[mask], "o", markersize=3)
    axes[0, 1].plot([0.4, 0.6], [0.4, 0.6], "k--")
    axes[0, 1].set_title("Zoom on the central region")

    axes[1, 0].plot(rho[:100], "b-o", markersize=3, linewidth=1)
    axes[1, 0].set_title(r"Time series of $\rho$ (first 100 iterations)")
    axes[1, 0].set_xlabel("n")

    axes[1, 1].hist(rho, bins=80, color="purple", alpha=0.7, edgecolor="k")
    axes[1, 1].set_title(r"Invariant measure (distribution of $\rho$)")

    fig.tight_layout()
    _save(fig, out_dir, f"rossler_return_map_alpha_{alpha}.png")


def plot_chaos(t, dist, ref, pert, alpha, out_dir):
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Sensitivity to initial conditions (delta x0 = 1e-8)")

    axs[0].semilogy(t, dist, "r")
    axs[0].set_title("Exponential divergence")
    axs[0].set_xlabel("Time"); axs[0].set_ylabel("Distance (log scale)")
    axs[0].grid(True, which="both", ls="-")

    axs[1].plot(t, ref[0], "b", label="Trajectory 1", alpha=0.6)
    axs[1].plot(t, pert[0], "r--", label="Trajectory 2 (perturbed)", alpha=0.6)
    axs[1].set_xlim(0, 50)
    axs[1].set_title("Time separation (variable x)")
    axs[1].legend()
    _save(fig, out_dir, f"rossler_chaos_alpha_{alpha}.png")


def plot_orbits(x, y, z, rho, orbits, section_idx, alpha, out_dir):
    rho_n, rho_n1 = rho[:-1], rho[1:]
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("Periodic orbits", fontsize=14)

    ax = fig.add_subplot(1, 2, 1)
    ax.plot(rho_n, rho_n1, ".", color="lightblue", label="Attractor")
    if orbits[4]:
        ax.plot(rho[orbits[4]], rho[orbits[4]], "o", markersize=12, label="Period 4")
    if orbits[2]:
        p2 = np.array(orbits[2])
        ax.plot(rho[p2], rho[p2 + 1], "o", markersize=6, label="Period 2")
    ax.set_xlabel(r"$\rho_n$"); ax.set_ylabel(r"$\rho_{n+1}$")
    ax.set_title("Orbits on the 1D map")
    ax.legend()

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.plot(-x, y, -z, color="blue", alpha=0.1)
    if orbits[4]:
        i4 = [section_idx[i] for i in orbits[4]]
        ax.scatter(-x[i4], y[i4], -z[i4], c="red", s=50, label="P4 (3D)", depthshade=False)
    if orbits[2]:
        i2 = [section_idx[i] for i in orbits[2]]
        ax.scatter(-x[i2], y[i2], -z[i2], c="orange", marker="s", s=100,
                   label="P2 (3D)", depthshade=False)
    ax.set_title("3D location of the orbits")
    ax.set_xlabel("-x"); ax.set_ylabel("y"); ax.set_zlabel("-z")
    ax.legend()

    fig.tight_layout()
    _save(fig, out_dir, f"rossler_orbits_alpha_{alpha}.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--alpha", type=float, default=0.86,
                   help="Sprott-Li parameter (default: 0.86, attractor D)")
    p.add_argument("--t-end", type=float, default=300.0,
                   help="integration time (default: 300)")
    p.add_argument("--out-dir", type=Path, default=Path("figures"),
                   help="output directory for the figures (default: figures)")
    p.add_argument("--show", action="store_true",
                   help="display the figures interactively")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.show:
        plt.switch_backend("Agg")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    alpha = args.alpha
    a, b, c = sprott_li_parameters(alpha)
    y0 = [0.1, 0.1, 0.1]
    print(f"Rössler system, alpha = {alpha}:  a = {a:.6f}  b = {b:.6f}  c = {c:.6f}")

    print("\n1. Numerical integration")
    t_rk45, t_rk4 = benchmark_integrators(a, b, c, y0, args.t_end)
    print(f"   SciPy RK45 (adaptive)  : {t_rk45:.4f} s")
    print(f"   Hand-written RK4 (h=0.01): {t_rk4:.4f} s")
    x, y, z = integrate(a, b, c, y0, args.t_end)

    print("\n2. Poincaré section")
    x_m, y_m, z_m = singular_point_minus(a, b, c)
    print(f"   Singular point S-: x = {x_m:.4f}, y = {y_m:.4f}, z = {z_m:.4f}")
    sec_y, sec_z, sec_idx = poincare_section(x, y, z, x_m)
    print(f"   Section points detected: {len(sec_y)}")

    print("\n3. First-return map")
    # the section is plotted in the (y, -z) plane, so S- is (y_m, -z_m) there
    rho = radial_coordinate(sec_y, sec_z, y_m, -z_m)

    print("\n4. Periodic orbits")
    orbits = {p: find_periodic_orbits(rho, p, tol) for p, tol in ORBIT_TOLERANCES.items()}
    for p, found in orbits.items():
        print(f"   period {p}: {len(found)} orbit(s)")

    print("\n5. Figures")
    plot_overview(x, y, z, sec_y, sec_z, (x_m, y_m, z_m), rho, orbits, alpha, args.out_dir)
    plot_coloured_attractor(x, y, z, alpha, args.out_dir)
    plot_return_map(rho, alpha, args.out_dir)
    t, dist, ref, pert = divergence(a, b, c, y0)
    plot_chaos(t, dist, ref, pert, alpha, args.out_dir)
    plot_orbits(x, y, z, rho, orbits, sec_idx, alpha, args.out_dir)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
