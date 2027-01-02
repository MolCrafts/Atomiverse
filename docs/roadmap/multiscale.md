# Multiscale Methods and Properties

Tutorial: [Environment](../tutorial/molecular-environment.md) · [charges](../tutorial/ch20-hf-properties-environment.md).

Charges, continuum solvent, QM/MM, embedding, relativity, and intermolecular
corrections. Legend: [Roadmap index](index.md). Trajectory observers:
[Observables](observables.md).

## 1. Atomic charges

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Mulliken | ✓ | ✓ | |
| Löwdin charge and spin | ✓ | ◐ | CUDA standalone `with_lowdin()`, PySCF Cartesian RHF water (STO-3G and 6-31G*) and UHF OH (STO-3G s/p) (`scf/properties/lowdin.cpp`) CPU Python RHF and UHF match PySCF 2.15.1 for water, OH and AuH with def2-ECP. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties) [evidence](../../integration/lowdin_ecp.cpp) |
| Merz–Kollman / CHELPG | ✓ | ✓ | C++ RHF/6-31G* water and supplied potentials, PySCF 2.15.1 (`h2o_esp`). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties) Python CPU grids and retained RHF fits (`h2o_esp.py`). |
| AM1-BCC (GAFF) / ABCG2 (GAFF2) | ✓ | ✓ | `AM1BCCCharges` matches AmberTools for phenol and acetate within 6e-4 e per atom. CUDA solves FP64 closed-shell CHNO including ions. molpy performs graph corrections on the host |
| NPA | ✓ | ✓ | Molecular RHF water (STO-3G, Cartesian 6-31G*, spherical def2-SVP) and UHF OH and water cation doublets (STO-3G) against PySCF 2.15.1 via [`npa(frame)`](../tutorial/ch20-hf-properties-environment.md#natural-populations-from-python). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/npa) |
| Gasteiger–Marsili (PEOE) | ✓ | ✓ | `GasteigerCharges.assign` and `Evaluate.run(frame)` match AmberTools 26.0 (`antechamber -c gas -eq 0`) on eight connected explicit-hydrogen graphs, including acetate and methylammonium. GAS labels match exactly and per-atom charges agree within 5 × 10⁻⁷ e. Use `device="cuda"` on a GPU with cooperative launch support. CUDA accepts one connected molecule with distinct bonds and at most 1,073,741,823 bonds (two directed entries per bond). |
| Hirshfeld (Gaussian proatoms) | ✓ | ✓ | `hirshfeld_charge` partitions a sampled molecular density with explicit species exponents. [Example](../tutorial/ch20-hf-properties-environment.md#hirshfeld-charges-from-a-density-grid) and analytic and PySCF checks in [`multiscale/hirshfeld`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/hirshfeld). CPU Python `atv.scf.hirshfeld_charge` accepts a NumPy density grid and returns charges in Frame units. [evidence](../../python/tests/test_hirshfeld.py) |
| Single-stage RESP from supplied potentials | ✓ | ○ | Independent charges with one molecular constraint, checked against AmberTools 26.0. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/resp) |
| Two-stage RESP with equivalent and frozen sites | ✓ | ○ | [evidence](../../python/tests/test_resp_charges.py) |
| QEq (population analysis) | ✓ | ✓ | Classical QEq MD: [Force Fields](force-fields.md) · [Fixed-geometry charges and full QEq energy](../tutorial/ch20-hf-properties-environment.md#qeq-charges-at-fixed-geometry) [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qeq_population) |

## 2. Implicit solvent

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| C-PCM / COSMO / IEF-PCM | ✓ | ○ | `WithSolvent`; energy in the Fock build and Python `scf.CPCM` for molecular RHF energies. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/solvation/cpcm.py) WithSolvent continuum energies, including molecular RHF CPCM and UHF UHFCPCM in Python [evidence](../../python/tests/test_scf.py) Python RKSCPCM and UKSCPCM energies on the total density, tested against solvated and vacuum PBE |
| C-PCM free-energy forces | ✓ | ○ | |
| OBC-II generalized Born with ACE | ✓ | ✓ | Single-rank, single-device `GbObc2` via C++ `Evaluate`, checked against OpenMM Reference with and without a cutoff (including periodic images). CPU Python `Evaluate` also preserves shuffled molpy rows across repeated calls. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/gb_obc2) Single-device CUDA Python `Evaluate` also matches the pins after repeated calls with shuffled rows. CPU Evaluate supports finite nonnegative kappa with a half list, checked against OpenMM Reference energies and forces with and without ACE in open and periodic systems. CUDA remains zero salt. [evidence](../../python/tests/test_gb_obc_salt.py) |
| OBC-I generalized Born with ACE | ✓ | ✓ | Single-rank zero-salt `GbObc1` through Python `Evaluate`, checked against OpenMM Reference with and without cutoffs, including periodic images. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/gb_obc1) Single-device CUDA Python `Evaluate` also matches the pins after repeated calls with shuffled rows. CPU Evaluate supports finite nonnegative kappa with a half list, checked against OpenMM Reference energies and forces with and without ACE in open and periodic systems. CUDA remains zero salt. [evidence](../../python/tests/test_gb_obc_salt.py) |
| HCT generalized Born with ACE | ✓ | ○ | Single-rank zero-salt GbHct with ACE through Evaluate. OpenMM Reference energy and force pins cover open and both cutoff modes. [evidence](../../python/tests/test_gb_hct.py) |
| GBn2 generalized Born with ACE | ✓ | ○ | [evidence](../../python/tests/test_gb_n2.py) |
| GBn generalized Born with ACE | ✓ | ○ | Single-rank zero-salt GbN through Python Evaluate with a covering half list. OpenMM Reference energies and forces for open, nonperiodic cutoff and periodic cutoff modes. [evidence](../../python/tests/test_gb_n.py) |
| Linearized Poisson–Boltzmann reaction in a fixed sphere | ✓ | ○ | PbSphere through Evaluate and single_point, checked against the spherical Green function. [evidence](../../tests/cpu/potentials/test_pb_sphere.cpp) |
| Molecular linearized Poisson–Boltzmann polar energy | ✓ | ○ | [evidence](../../python/tests/test_pb_molecular.py) |
| SMD / other GB models / PB / nonequilibrium PCM | ○ | ○ | |
| Vertical nonequilibrium C-PCM free energy | ✓ | ○ | Molecular RHF with frozen slow polarization and a self-consistent optical response. [evidence](../../python/tests/test_scf.py) |

## 3. QM/MM

Compose under one outer Driver: MM evaluator + `Qmmm*.set_evaluator(QM…)`.
QM region = `kAtomQm` membership mask (0/1); QM species from
`kAtom_atomic_number`, MM pair tables from the force-field `kAtom_type`;
link cuts derived from mask × bonds.

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Mechanical embedding | ✓ | ○ | `QmmmMechanical` RHF, link projection and OpenMM cross forces [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qmmm) Python Evaluate with capped vacuum RKS/PBE, projected link forces and independent classical cross charges. [evidence](../../python/tests/test_qmmm_mechanical.py) |
| Three-layer mechanical ONIOM | ✓ | ○ | Nonperiodic QmmmOniom with nested RHF regions, link forces and classical subtraction [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/oniom_three) |
| Electrostatic embedding | ✓ | ○ | `QmmmElectrostatic` Python Evaluate with RHF, RKS or nuclear charges [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qmmm_electrostatic) UHF and PBE UKS doublet energies and forces on QM atoms and MM sites checked against PySCF. [evidence](../../python/tests/test_qmmm_electrostatic.py) |
| Polarizable embedding | ✓ | ○ | `QmmmPolarizable` [evidence](../../python/tests/test_qmmm_polarizable.py) |
| Two-layer ONIOM (subtractive) | ✓ | ○ | `QmmmOniom` with vacuum RHF and classical subtraction [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/oniom) |
| Link atoms | ✓ | ○ | |
| QM/MM MD | ✓ | ○ | Same composition as AIMD |
| QM/MM geometry opt | ✓ | ○ | Mechanical RHF with Minimize and independent PySCF and OpenMM gradients [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/multiscale/qmmm_opt) Electrostatic RHF with fixed-cell Minimize, link forces and MM reactions [evidence](../../python/tests/test_qmmm_electrostatic.py) |
| Periodic / PME QM/MM | ◐ | ○ | [evidence](../../python/tests/test_qmmm_oniom.py) |
| Excited-state QM/MM | ○ | ○ | |

## 4. Embedding and relativity

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Fixed point-charge embedding | ✓ | ✓ | Standalone RHF/STO-3G energy and analytic nuclear and site forces against PySCF 2.15.1, including displaced and zero-charge controls |
| Uniform external E-field | ✓ | ○ | + analytic forces |
| ECP | ✓ | ○ | Semi-numerical forces |
| x2c-1e | ✓ | ○ | Analytic nuclear forces. No device path |
| DKH / ZORA / SOC / 4c | ○ | ○ | |
| FDE / DMET / PBE embedding | ◐ | ○ | [evidence](../../python/tests/test_dmet.py) |

## 5. Intermolecular

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Counterpoise correction | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf) [evidence](../../python/tests/test_counterpoise.py) |
| SAPT / EDA families | ◐ | ○ | [evidence](../../python/tests/test_almo_eda.py) [evidence](../../tests/cpu/scf/test_almo_eda.cpp) |

## 6. Atoms and continuum

Guide: [atoms on a solid](../user-guide/finite-elements.md#tie-atoms-to-a-moving-solid).
`ContinuumTie` joins atoms to a solid that `ElasticSolid` or another program
moves; the elements and materials are listed under [Finite elements](finite-elements.md).

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Atoms tied to an elastic solid | ✓ | ○ | `ContinuumTie` with `ElasticSolid`. 1D against an exact normal mode to 1e-11 of the amplitude; 3D conserves energy to second order (`examples/cpp/13_continuum_3d.cpp`). Follows a barostat and runs on several MPI ranks, but the Python launcher does not carry it [evidence](../../examples/cpp/12_continuum_1d.cpp) The barostat and spatial decomposition results above apply to external forces. `add_surface_ties` maps points to triangular or bilinear faces. [Mass projection](../../tests/cpu/dynamics/test_md.cpp) requires a full frame, a fixed cell and ordinary velocity Verlet. [evidence](../../tests/cpu/multiscale/test_continuum_tie.cpp) |
| Atoms tied to a solid in another program | ✓ | ○ | Text protocol over a pipe, reduced units; within 1e-13 of a separate reference at every step [evidence](../../examples/extensions/continuum_coupling/elastic_block.py) |
| Static coupling, heat exchange, moving contact | ◐ | ○ | [Static elastic coupling](../../python/tests/test_static_continuum_tie.py) to prescribed atoms and frictionless moving contact on linear tetrahedra on one rank, with analytic atom and nodal forces. Heat exchange remains open. [evidence](../../python/tests/test_continuum_contact.py) |
