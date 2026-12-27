# Electrodes and Classical Electrochemistry

Tutorial: [Electrodes](../tutorial/electrodes.md).

Constant-potential electrodes are **Components on `cpu::md::MD`**, not a
driver category. Membership is atom type on the Frame
(`add_electrode(type, psi)`); solved charges write `kAtom_charge`. See the tables for
backend coverage. Legend: [Roadmap index](index.md).

Anchors: MetalWalls (`c8ad175d`), LAMMPS ELECTRODE, or literature closed forms
under `md`.

## 1. Charge solvers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Const-pot BO (Cholesky) | ✓ | ○ | `ConstPotBO` |
| Const-pot CG | ✓ | ○ | Large electrodes |
| MaZe (symplectic / adiabatic) | ✓ | ○ | |
| Per-electrode Ψ + η | ✓ | ○ | |
| Constant charge (conq) | ✓ | ○ | |
| Electroneutrality (electrode / global) | ✓ | ○ | |
| Gaussian electrode charge | ✓ | ✓ | Fixed charges via `PairGaussianCoul`, with optional self energy (E2). Single-GPU C++ Evaluate client in `regressions/md/constant-potential/gaussian-coul-tiles.cpp` and CPU Python Evaluate replay in `regressions/md/constant-potential/gaussian-coul-python.py`. |
| Thomas–Fermi metallicity | ✓ | ○ | + Voronoi volumes |
| Charge ASPC predictor | ✓ | ○ | |
| Electrode atom forces / charging work | ✓ | ○ | [evidence](../../regressions/md/electrode-observables) |
| Frozen electrode atoms | ✓ | ○ | |
| QEq (bulk, ≠ electrode) | ✓ | ✓ | LAMMPS 22 Jul 2025 point charges, see [Force Fields](force-fields.md) |
| MPI charge halo | ✓ | ○ | `const-pot-charge-halo-mpi` |

## 2. Fields and mechanics

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Piston electrode (P_z) | ✓ | ○ | |
| Finite-field + single electrode | ✓ | ○ | Dufils |
| Displacement D-field | ✓ | ✓ | `FixDfield` vacuum coupling, xyz in LJ, real and metal units |
| Constant-D polarization feedback | ✓ | ✓ | `FixDfield` with itinerant P_z in orthorhombic cells. See `regressions/md/electric-fields/dfield.cpp` for the single-rank MD replay. |

General E-fields: [MD § Nonequilibrium](molecular-dynamics.md#4-nonequilibrium).

## 3. Polarizable coupling

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PIM self-consistent dipoles | ✓ | ✓ | `PimInducedDipole` via C++ Evaluate and MD (single GPU), including Thole and Tang–Toennies damping. See `regressions/md/polarizable/REFERENCE.md`. |
| XL dipoles | ✓ | ○ | |
| Dipole ⊕ electrode joint SCF | ✓ | ○ | No Ewald yet |
| AIM / DAIM | ○ | ○ | Blocked |

## 4. Observers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Electrode Q(t) | ✓ | ○ | |
| Capacitance from ⟨δQ²⟩ | ✓ | ○ | Limmer closed form |
| Potential profile Ψ(z) | ✓ | ○ | Python `md.PotentialProfile` via local `MD.set_observer`, planar Poisson E10 [evidence](../../regressions/md/electrode-observables) |
| Voronoi volume / classical P | ✓ | ○ | [evidence](../../regressions/md/thomas-fermi) |
| C_QQ(τ) / elastance | ✓ | ○ | Local Python MD with ConstPotBO, retained group-zero charge covariance, spectral condition and integral capacitance [evidence](../../regressions/md/electrode-observables) |

## Gaps / out of scope

| Item | Status |
| ---- | ------ |
| Full 2D-PBC Ewald electrochemical cell | ○ Gaussian constant-potential electrodes remain open. The separate [point-charge evaluator](force-fields.md#2-nonbonded) covers fixed charges only. |
| ML heterogeneous electrodes | Blocked |
| PLUMED bridge | In-tree `cpu/bias/` instead |
