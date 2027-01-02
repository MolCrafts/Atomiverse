# Electrodes and Classical Electrochemistry

Tutorial: [Electrodes](../tutorial/electrodes.md).

Constant-potential electrodes are **Components on MD**, not a
driver category. Membership is atom type on the Frame
(`add_electrode(type, psi)`); solved charges write `kAtom_charge`. The constrained two-site decks in
[`md/constant-potential/const-pot-bo-constrained.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-potential/const-pot-bo-constrained.cpp) exercise the
public MD driver at initialization and after two steps. Legend: [Roadmap index](index.md).

Anchors: MetalWalls (`c8ad175d`), LAMMPS ELECTRODE, or literature closed forms
under `md`.

## 1. Charge solvers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Const-pot BO (Cholesky) | ✓ | ✓ | Cached elastance and constraint factors [evidence](../../python/tests/test_md_electrode_xy_images.py) |
| Const-pot CG | ✓ | ○ | Large electrodes [evidence](../../python/tests/test_md_electrode_cg.py) |
| MaZe (symplectic / adiabatic) | ✓ | ○ | |
| Per-electrode Ψ + η | ✓ | ✓ | Unequal widths and an off-axis ion |
| Full 2D-PBC Ewald electrochemical cell | ✓ | ○ | Dense neutral ConstPotBO with open z. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-ewald-2d) Neutral Cholesky or conjugate gradients with open z. [evidence](../../python/tests/test_md_electrode_slab_cg.py) |
| Constant charge (conq) | ✓ | ✓ | Prescribed totals, mixed control and solved potentials. [Python evidence](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-charge) |
| Electroneutrality (electrode / global) | ✓ | ✓ | Zero and nonzero totals; a constant-charge (conq) group replaces it |
| Gaussian electrode charge | ✓ | ✓ | Fixed charges via `PairGaussianCoul`, with optional self energy (E2). Single-GPU C++ Evaluate client in [`md/constant-potential/gaussian-coul-tiles.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-potential/gaussian-coul-tiles.cpp) and CPU Python Evaluate replay in [`md/constant-potential/gaussian-coul-python.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-potential/gaussian-coul-python.py). Pass `cuda` to that replay for one GPU or `both` to compare directly with CPU, including the five-site plate. |
| Thomas–Fermi metallicity | ✓ | ○ | + Voronoi volumes and uniform density for finite images and exact open-z Ewald slabs. [evidence](../../python/tests/test_md_electrode_ewald_2d.py) [evidence](../../python/tests/test_md_electrode_thomas_fermi.py) |
| Charge ASPC predictor | ✓ | ○ | [evidence](../../python/tests/test_md_electrode_cg.py) [evidence](../../python/tests/test_md_electrode_slab_aspc.py) |
| Electrode atom forces / charging work | ✓ | ✓ | Point-ion force and applied-potential work, checked separately from Gaussian pair forces. [Evidence](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) |
| Frozen electrode atoms | ✓ | ○ | |
| QEq (bulk, ≠ electrode) | ✓ | ✓ | LAMMPS 22 Jul 2025 point charges, see [Force Fields](force-fields.md) |
| MPI charge halo | ✓ | ○ | `const-pot-charge-halo-mpi` |

## 2. Fields and mechanics

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Piston electrode (P_z) | ✓ | ○ | |
| Finite-field + single electrode | ✓ | ○ | Dufils [evidence](../../python/tests/test_md_electrode_finite_field.py) |
| Normal field in open-z Gaussian electrode cells | ✓ | ○ | [evidence](../../python/tests/test_md_electrode_finite_field.py) |
| Displacement D-field | ✓ | ✓ | `FixDfield` vacuum coupling, xyz in LJ, real and metal units |
| Constant-D polarization feedback | ✓ | ✓ | `FixDfield` with itinerant P_z in orthorhombic cells. See [`md/electric-fields/dfield.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electric-fields/dfield.cpp) for the single-rank MD replay. |

General E-fields: [MD § Nonequilibrium](molecular-dynamics.md#4-nonequilibrium).

## 3. Polarizable coupling

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PIM self-consistent dipoles | ✓ | ✓ | `PimInducedDipole` via C++ Evaluate and MD (single GPU), including Thole and Tang–Toennies damping. See [`md/polarizable/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/polarizable/REFERENCE.md). Local Python Evaluate and MD with Thole and Tang–Toennies damping [evidence](../../python/tests/test_pim_induced_dipole.py) |
| XL dipoles | ✓ | ○ | |
| Dipole ⊕ electrode joint SCF | ✓ | ○ | Minimum images or neutral 3D conducting Ewald including forces, virial and work. [evidence](../../python/tests/test_dipole_electrode_joint.py) Python supports moving electrodes in the minimum-image iteration. Open-z planar Ewald also includes forces, virial and applied work. |
| AIM / DAIM | ✓ | ○ | The CPU computes nearest-image short-range energy, forces and virial for quadrupolar AIM and dipolar DAIM with one deformable species and rigid ligands. [evidence](../../python/tests/test_aspherical_ion.py) |

## 4. Observers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Electrode Q(t) | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) Latest totals on both backends. CPU capture_every retains ordered step histories for molpy covariance and fluctuation capacitance. Local MD capture_every retains ordered histories for molpy covariance and fluctuation capacitance. CUDA Python supports fixed charges on one GPU. |
| Capacitance from ⟨δQ²⟩ | ✓ | ○ | Limmer closed form [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) |
| Potential profile Ψ(z) | ✓ | ✓ | Python `md.PotentialProfile` via local `MD.set_observer`, planar Poisson E10 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) |
| Species density profile ρ_s(z) | ✓ | ○ | Python `md.SpeciesDensityProfile` via local `MD.set_observer`, exact layer populations at two volumes [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) |
| Voronoi volume / classical P | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/thomas-fermi) Python `md.ClassicalPolarization` via local `MD.set_observer` [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/classical-polarization) Classical polarization covers orthorhombic and tilted cells on both backends. `md.VoronoiVolume` requires a fully periodic orthorhombic box. The CUDA site volumes agree with analytic FCC and unequal slab volumes and conserve the box volume in double precision. [evidence](../../tests/cpu/observe/test_voronoi_volume.cpp) [evidence](../../tests/cuda/observe/test_voronoi_volume.cu) |
| C_QQ(τ) / elastance | ✓ | ○ | Local Python MD with ConstPotBO, retained group-zero charge covariance, spectral condition and integral capacitance [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-observables) [evidence](../../regressions/test_electrode_response.py) |

## Gaps / out of scope

| Item | Status |
| ---- | ------ |
| Full 2D-PBC Ewald electrochemical cell | ◐ CUDA remains open. See Charge solvers above. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electrode-ewald-2d) |
| ML heterogeneous electrodes | Blocked |
| PLUMED bridge | In-tree `cpu/bias/` instead |
