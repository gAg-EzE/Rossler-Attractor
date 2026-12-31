# Rössler Attractor Analysis

> **Status:** only this README is online for now. The source code, results and figures described below have not been uploaded yet.

Numerical study of the chaotic **Rössler system** in Python: integration, Poincaré section,
first-return map, detection of periodic orbits and sensitivity to initial conditions.

Master 1 CHPS (High-Performance Computing and Simulation), Université de Perpignan Via Domitia,
semester 1 (2025–2026). Supervised by Martin Rosalie.

<!-- ![Overview of the attractor, its Poincaré section and its first-return map](figures/rossler_overview_alpha_0.86.png) -->

## The system

$$\dot x = -y - z, \qquad \dot y = x + a y, \qquad \dot z = b + z (x - c)$$

with the Sprott–Li parametrisation $a = 0.2 + 0.09\,\alpha$, $b = 0.2 - 0.06\,\alpha$, $c = 5.7 - 1.18\,\alpha$.
This project studies the attractor obtained for $\alpha = 0.86$ (attractor *D* of the bifurcation diagram);
the code accepts any value of `--alpha`.

## What the code does

| Step | Method |
|------|--------|
| Integration | SciPy `solve_ivp` (RK45, adaptive) compared with a hand-written fixed-step RK4 (roughly 5x slower in our runs) |
| Poincaré section | Plane $x = x_-$, where $x_-$ is the x-coordinate of the singular point $S_-$ (computed analytically). Crossings are located by linear interpolation. |
| First-return map | Radial distance $\rho_n$ of each section point to $S_-$, normalised to [0, 1], plotted as $\rho_{n+1}$ against $\rho_n$ |
| Periodic orbits | Candidates of period 1, 2 and 4 are points where $\lvert\rho_{n+p}-\rho_n\rvert$ is below a tolerance |
| Chaos | Two trajectories started $10^{-8}$ apart in $x_0$ and the growth of their distance |

Results for $\alpha = 0.86$ (integration over $t \in [0, 300]$, first 10 % discarded as transient):
53 section points, no period-1 orbit, 2 period-2 candidates and 4 period-4 candidates.
The orbits are detected with tolerances on a short series, so they should be read as candidates, not as proven orbits.

## Quick start

```bash
git clone https://github.com/GAG-EZE/Rossler-Attractor.git
cd Rossler-Attractor
pip install -r requirements.txt
python rossler_analysis.py
```

Options:

```text
--alpha ALPHA     Sprott-Li parameter (default: 0.86)
--t-end T_END     integration time (default: 300)
--out-dir DIR     where the figures are written (default: figures)
--show            also display the figures interactively
```

## More figures

<!--
| First-return map | Periodic orbits |
|---|---|
| ![First-return map analysis](figures/rossler_return_map_alpha_0.86.png) | ![Periodic orbits](figures/rossler_orbits_alpha_0.86.png) |
-->

<!--
| Sensitivity to initial conditions | Attractor coloured by time |
|---|---|
| ![Divergence of two close trajectories](figures/rossler_chaos_alpha_0.86.png) | ![Attractor coloured by time](figures/rossler_attractor_coloured_alpha_0.86.png) |
-->

## Repository layout

```text
rossler_analysis.py   all the code (functions + command-line entry point)
figures/              figures generated for alpha = 0.86
docs/                 project presentation (in French)
requirements.txt
```

## Documentation

The full presentation (theory, method, interpretation) is in French:
`docs/rossler_presentation_fr.pdf`.

## References

1. O. E. Rössler, "An equation for continuous chaos", *Physics Letters A* 57(5), 1976, 397–398.
2. J. C. Sprott and C. Li, "Asymmetric Bistability in the Rössler System", *Acta Physica Polonica B* 48(1), 2017, 97. doi:10.5506/aphyspolb.48.97
3. R. Barrio, F. Blesa and S. Serrano, "Qualitative analysis of the Rössler equations: Bifurcations of limit cycles and chaotic attractors", *Physica D* 238(13), 2009, 1087–1100. doi:10.1016/j.physd.2009.03.010

## Authors

Komlan Gagnon and Michelle Meyou.

## License

MIT, see LICENSE.
