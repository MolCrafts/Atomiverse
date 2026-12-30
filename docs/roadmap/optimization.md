# Geometry Optimization and Reaction Paths

Tutorial: [Geometry optimization](../tutorial/ch12-geometry-optimization.md).

`cpu::minimizer::Minimize` / `cuda::minimizer::Minimize` host any
force-providing evaluator. Convergence is a Criterion
(`ForceConverged` / `PressureConverged` / `StressConverged`), not an optimizer
flag. Legend: [Roadmap index](index.md).

## 1. Minimizers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| L-BFGS | ✓ | ✓ | Strong Wolfe, Armijo or a fixed step on both. A failed line search resets the history and retries steepest descent, then stops unconverged (`lbfgs_line_search_failed`) instead of raising; CG restarts the same way. L-BFGS can measure a stationary origin twice without moving it. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/lbfgs-stationary-roundoff) Local CPU Python exposes all three modes. CUDA Python accepts the default strong Wolfe search. [evidence](../../python/tests/test_minimizer_line_search.py) |
| Polak–Ribière⁺ CG | ✓ | ✓ | Nonlinear CG default, with the line search of L-BFGS in local CPU Python. CUDA Python accepts the default strong Wolfe search. [evidence](../../python/tests/test_minimizer_line_search.py) |
| Fletcher–Reeves CG | ✓ | ✓ | Fixed-step C++ `CGFormula::FletcherReeves`, analytic steps and OpenMM energies and forces in [`minimizer/fr-cg`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/fr-cg) including the local CPU Python replay with `CG(fixed_fletcher_reeves=True)`. The same Python call supports local CUDA with harmonic bonds. Use `replay.py --device cuda` for paired FP64 checks including virials. The linked replay uses the former keyword. Now select `formula=CGFormula.fletcher_reeves` and `line_search=LineSearchMode.fixed` for that case. Local CPU Python also accepts Armijo and strong Wolfe. [evidence](../../python/tests/test_minimizer_line_search.py) |
| FIRE | ✓ | ✓ | FIRE 1.0 trajectory and global mixing checked against closed-form harmonic bonds ([`minimizer/fire-quadratic`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/fire-quadratic)) · Python Minimize on CPU and CUDA checks drift clipping and early stopping, with OpenMM pins for energy and forces. |
| Steepest descent | ✓ | ✓ | Mass-weighted C++ and Python Minimize steps with an optional per-atom max_step and single-rank atoms.fixed. Analytic trajectories and OpenMM anchor reactions. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/sd) |
| Device convergence and line-search decisions | — | ✓ | Bounded submission with BondHarmonic and PairLJCut. Host-only criteria and components without device predicates keep synchronous dispatch. See [`minimizer/fire-quadratic`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/fire-quadratic). |
| Cartesian coordinates | ✓ | ✓ | |
| Fixed Cartesian atoms | ✓ | ✓ | Single-rank `atoms.fixed` with fixed-cell CG, L-BFGS, FIRE and steepest descent. Analytic and OpenMM checks in [`minimizer/fixed-atom`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/fixed-atom). |
| Fixed Cartesian components | ✓ | ○ | Single-rank fixed-cell CG, L-BFGS, FIRE and steepest descent. Tag-based Cartesian locks and analytic harmonic reactions. [evidence](../../python/tests/test_minimize_fixed_axes.py) |
| Internal / redundant internals | ✓ | ✓ | Single-rank, fixed-cell C++ `InternalCoordinates` with optional Cartesian anchors. Wilson matrix and OpenMM checks in [`minimizer/internal-coordinates`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/internal-coordinates). Python exposes the optimizer for local CPU runs. |
| Variable-cell (iso / aniso / joint atom+cell) | ✓ | ✓ | C++ Minimize on both backends, Python cell optimizers on CPU. Periodic harmonic and LJ checks against OpenMM Reference and analytic strain derivatives in [`minimizer/cell-relax`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/cell-relax). The evaluator must support the cell geometry. CUDA Python also supports AnisotropicCellRelax with periodic harmonic bonds and independent StressConverged axes. CUDA Python supports JointIsotropicRelax with PressureConverged and ForceConverged for local periodic harmonic bonds. CPU AnisotropicCellRelax also accepts independent normal pressures with frozen axes and matching stress convergence. [evidence](../../python/tests/test_minimizer.py) |
| Variable-cell (triclinic) | ✓ | ○ | Zero-target symmetric strain with affine remapping. Public Python Minimize checked against OpenMM and analytic strain derivatives in [`minimizer/triclinic-cell-relax`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/triclinic-cell-relax). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/triclinic-cell-relax) CPU supports six independent normal and shear pressure targets with inactive components and strict convergence on the refreshed virial. [evidence](../../python/tests/test_minimizer.py) |
| Constrained opt | ◐ | ◐ | Single-rank fixed-cell distance constraints by bond type with projected gradients. Analytic and OpenMM checks in [`minimizer/distance-constraints-opt`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/distance-constraints-opt). Single-rank fixed-cell projected gradients for bond lengths and CPU bond angles by topology type. Components with bends support up to 24 independent active constraints. Torsion targets remain open. [evidence](../../python/tests/test_projected_gradient.py) |

CPU PME/PPPM use `FFTW_ESTIMATE` plans, so a minimization or trajectory is
bit-reproducible across processes for a given thread count (a timed
`FFTW_MEASURE` plan could change the rounding between runs).
Cell steps consume extensive `kStress` [eV]; consumers divide by \(V\).
GPW/PW CELL_OPT productized. PR-NPT dynamics lives under
[MD](molecular-dynamics.md), not here.
CPU `CellList` evaluators require orthorhombic cells and reject shear;
triclinic cell updates require an evaluator with triclinic support.

## 2. Transition states and paths

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Replica storage and expansion | ✓ | ✓ | Linear and identity bands preserve global tags, stop collectively and collapse to one image. CUDA replay supports harmonic bonds and graph-capturable band operations only. Analytic case in [`path/replica-storage`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/replica-storage) |
| NEB prescribed initial band | ✓ | ○ | [evidence](../../python/tests/test_path.py) |
| CI-NEB | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/chain-of-states) [evidence](../../python/tests/test_path.py) Python NEB sums callbacks, LJCut with an explicit neighbor list, and optional harmonic or Class2 bonds on interpolated or prescribed bands. [evidence](../../python/tests/test_neb_evaluators.py) |
| Dimer | ✓ | ✓ | Cartesian rotation and reflected translation via `Dimer::run`. Signed and coupled quadratic checks in [`path/saddle-search`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/saddle-search). [evidence](../../python/tests/test_dimer.py) |
| Growing string | ✓ | ○ | Growing a path requires inserting images during optimization. [evidence](../../python/tests/test_path.py) |
| Fixed-image simplified string | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/chain-of-states) |
| Fixed substrate atoms in NEB and string paths | ✓ | ○ | [evidence](../../python/tests/test_path_fixed_class2.py) |
| Fixed Cartesian axes in dimer searches | ✓ | ○ | [evidence](../../python/tests/test_dimer.py) |
| IRC | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/saddle-search) |
| Eigenvector-following TS | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/ef-ts) |
| MECP / conical intersection | ◐ | ○ | Smooth two-surface MECP. Conical intersections remain open. [evidence](../../tests/cpu/path/test_mecp.cpp) |
| Basin / minima hopping | ✓ | ○ | Single-rank fixed-cell Metropolis [basin hopping](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/basin-hopping) and isolated-system minima hopping with adaptive NVE escapes in C++ and Python. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/minimizer/minima-hopping) |
