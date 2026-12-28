# Geometry Optimization and Reaction Paths

Tutorial: [Geometry optimization](../tutorial/ch12-geometry-optimization.md).

`cpu::minimizer::Minimize` / `cuda::minimizer::Minimize` host any
force-providing evaluator. Convergence is a Criterion
(`ForceConverged` / `PressureConverged` / `StressConverged`), not an optimizer
flag. Legend: [Roadmap index](index.md).

## 1. Minimizers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| L-BFGS | ✓ | ✓ | CPU: a failed line search resets the history and retries steepest descent, then stops unconverged (`lbfgs_line_search_failed`) instead of raising; CG restarts the same way · CPU L-BFGS can measure a stationary origin twice without moving it. [evidence](../../regressions/minimizer/lbfgs-stationary-roundoff) CUDA Armijo supports the same stationary check through Python Minimize with PairLJCut and harmonic bonds. Exhaustion restores the origin and raises RuntimeError. |
| Polak–Ribière⁺ CG | ✓ | ✓ | Nonlinear CG default |
| Fletcher–Reeves CG | ✓ | ✓ | Fixed-step C++ `CGFormula::FletcherReeves`, analytic steps and OpenMM energies and forces in `regressions/minimizer/fr-cg/` including the local CPU Python replay with `CG(fixed_fletcher_reeves=True)`. The same Python call supports local CUDA with harmonic bonds. Use `replay.py --device cuda` for paired FP64 checks including virials. |
| FIRE | ✓ | ✓ | FIRE 1.0 trajectory and global mixing checked against closed-form harmonic bonds (`regressions/minimizer/fire-quadratic`) · Python Minimize on CPU and CUDA checks drift clipping and early stopping, with OpenMM pins for energy and forces. |
| Steepest descent | ✓ | ✓ | Mass-weighted C++ and Python Minimize steps with an optional per-atom max_step and single-rank atoms.fixed. Analytic trajectories and OpenMM anchor reactions. [evidence](../../regressions/minimizer/sd) |
| Device convergence and Armijo decisions | — | ✓ | Bounded submission with BondHarmonic and PairLJCut. Host-only criteria and components without device predicates keep synchronous dispatch. See `regressions/minimizer/fire-quadratic/`. |
| Cartesian coordinates | ✓ | ✓ | |
| Fixed Cartesian atoms | ✓ | ✓ | Single-rank `atoms.fixed` with fixed-cell CG, L-BFGS, FIRE and steepest descent. Analytic and OpenMM checks in `regressions/minimizer/fixed-atom/`. |
| Internal / redundant internals | ✓ | ✓ | Single-rank, fixed-cell C++ `InternalCoordinates` with optional Cartesian anchors. Wilson matrix and OpenMM checks in `regressions/minimizer/internal-coordinates/`. Python exposes the optimizer for local CPU runs. |
| Variable-cell (iso / aniso / joint atom+cell) | ✓ | ✓ | C++ Minimize on both backends, Python cell optimizers on CPU. Periodic harmonic and LJ checks against OpenMM Reference and analytic strain derivatives in `regressions/minimizer/cell-relax/`. The evaluator must support the cell geometry. CUDA Python also supports AnisotropicCellRelax with periodic harmonic bonds and independent StressConverged axes. CUDA Python supports JointIsotropicRelax with PressureConverged and ForceConverged for local periodic harmonic bonds. |
| Variable-cell (triclinic) | ✓ | ○ | Zero-target symmetric strain with affine remapping. Public Python Minimize checked against OpenMM and analytic strain derivatives in `regressions/minimizer/triclinic-cell-relax/`. [evidence](../../regressions/minimizer/triclinic-cell-relax) |
| Constrained opt | ◐ | ◐ | Single-rank fixed-cell distance constraints by bond type with projected gradients. Analytic and OpenMM checks in `regressions/minimizer/distance-constraints-opt/`. |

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
| Replica storage and expansion | ✓ | ✓ | Linear and identity bands preserve global tags, stop collectively and collapse to one image. CUDA replay supports harmonic bonds and graph-capturable band operations only. Analytic case in `regressions/path/replica-storage/` |
| CI-NEB | ✓ | ○ | [evidence](../../regressions/path/chain-of-states) |
| Dimer | ✓ | ✓ | Cartesian rotation and reflected translation via `Dimer::run`. Signed and coupled quadratic checks in `regressions/path/saddle-search`. |
| Growing string | ○ | ○ | Growing a path requires inserting images during optimization. |
| Fixed-image simplified string | ✓ | ✓ | [evidence](../../regressions/path/chain-of-states) |
| IRC | ✓ | ○ | [evidence](../../regressions/path/saddle-search) |
| Eigenvector-following TS | ✓ | ○ | [evidence](../../regressions/path/ef-ts) |
| MECP / conical intersection | ◐ | ○ | Smooth two-surface MECP. Conical intersections remain open. [evidence](../../regressions/path/mecp) |
| Basin / minima hopping | ✓ | ○ | Single-rank fixed-cell Metropolis [basin hopping](../../regressions/minimizer/basin-hopping) and isolated-system minima hopping with adaptive NVE escapes in C++ and Python. [evidence](../../regressions/minimizer/minima-hopping) |
