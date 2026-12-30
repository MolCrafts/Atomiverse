# Sampling and Free Energy

Tutorial: [Sampling and free energy](../tutorial/sampling.md).

The CPU `MC` driver uses an equilibrium outcome policy and a mover.
The `KMC` driver derives from `MC` and composes event and solver components.
Enhanced sampling is a textbook
suite, not a PLUMED replacement. Legend: [Roadmap index](index.md).

## 1. Monte Carlo

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| NVT Metropolis with shifted PairLJCut | ✓ | ✓ | Single-atom translations on one rank or device. Metropolis replay with LAMMPS 20250722 energies. |
| Translation rollback with shifted PairLJCut | ✓ | ✓ | Periodic images, energy, forces and virial after rejected neighbor rebuilds. See [`mc/metropolis/nvt_transaction`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/nvt_transaction). |
| NPT-MC | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis) |
| GCMC (μVT) | ✓ | ○ | Single insertable species [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/gcmc_population.py) One neutral guest species in an unbonded mixture [evidence](../../python/tests/test_mixture_gcmc.py) |
| Continuous-time kMC | ✓ | ✓ | Direct scheduler, user-supplied rates, discrete-state model [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/kmc-clock-proof) Fixed StateTransitions and LinearEventSelector on CUDA, including absorbing states and independent chains |
| Weighted mover composition | ✓ | ○ | One fixed-weight draw per trial, including nested selectors |
| Local polymer rotations, pivot, reptation | ✓ | ○ | Tag-selected paths, ordinary reptation uses linear homopolymers (pivot geometry and acceptance) [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/polymer-pivot-proof) |
| CBMC / fixed-endpoint CBMC | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/cbmc) Flexible paths with stationary branches or rigid translations of singly attached trees. Both modes score complete trial frames on one rank. |
| ConRot / parallel rotation | ✓ | ○ | The default local mode uses a reversible closure branch with a Jacobian correction, checked by analytic determinants and public MC rollback. The other mode samples isolated roots uniformly with reverse counts and Jacobians. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/local_closure) [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/complete_closure) |
| Intra-chain / inter-chain concerted rotation for semicrystalline interphases | ✓ | ○ | Requires a defined topology and interphase ensemble with fixed stems. Intrachain rotation samples labelled loops and ties. Interchain exchange joins matched cuts in labelled linear homopolymers with fixed outer beads and flexible exit bends. [Closure tests](../../tests/cpu/montecarlo/test_polymer_moves.cpp) [evidence](../../python/tests/test_mc.py) |
| Generalized reptation | ✓ | ○ | Variable-length linear homopolymers with uniform bonds and optional bending angles of one type at every interior bead [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/generalized-reptation) |
| Rigid molecule translations and rotations | ✓ | ○ | [evidence](../../python/tests/test_mc.py) |
| Semigrand transmutation | ✓ | ○ | Equal-mass binary label flips with LJCut. Shifted periodic pair energy and forces, binomial composition. [evidence](../../python/tests/test_semigrand_transmutation.py) |
| Atom identity exchange | ✓ | ○ | Fixed-composition site swaps between unbonded particles and between terminals with equal bond types on one center. Neither site may enter higher-order terms. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/identity_exchange) Fixed composition, unbonded or equal common-center terminal bonds with invariant typed angles, proper paths and ordered impropers. [evidence](../../python/tests/test_mc_identity_topology.py) The higher-order exclusion in the earlier record now applies only to unbonded sites. |
| Gibbs | ✓ | ○ | Particle transfers and uniform volume exchange between two unbonded periodic boxes at fixed total volume. [evidence](../../python/tests/test_gibbs.py) |
| Wang–Landau density of states | ✓ | ○ | Fixed volume and population, uniform bins, three-site exchange with minimum stage growth [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/wang-landau) |

## 2. Enhanced sampling

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Umbrella (Distance / Angle) | ✓ | ✓ | `HarmonicBias` with periodic OpenMM energy, force and virial pins |
| Umbrella (smooth coordination number) | ✓ | ○ | [evidence](../../python/tests/test_coordination_cv.py) |
| Python harmonic windows (distance, angle and signed torsion) | ✓ | ○ | Tag-based Evaluate and MD with OpenMM pins. |
| Python harmonic window for aligned RMSD | ✓ | ○ | Tagged reference Frame in Evaluate and MD. OpenMM pins. |
| Umbrella (Dihedral) | ✓ | ✓ | `HarmonicBias` with signed OpenMM torsion pins including planar and branch-cut cases and analytic force and virial pins for optional periodic differences on CPU. [evidence](../../python/tests/test_bias.py) [evidence](../../tests/cpu/bias/test_dihedral_cv.cpp) |
| Umbrella (aligned RMSD) | ✓ | ✓ | Single rank, fixed reference tags and whole Cartesian coordinates. C++ `Evaluate` and sorted MD continuation report energy, forces and all six virial components. OpenMM pins in [`sampling/rmsd`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/sampling/rmsd). |
| Flat-bottom and one-sided CV restraints | ✓ | ○ | [evidence](../../python/tests/test_flat_bottom_bias.py) |
| Well-tempered metaD (1D) | ✓ | ○ | Single-rank Metadynamics1D with analytic distance pins for constant and well-tempered hills, energies and forces through Python and C++ MD. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/sampling/metadynamics) Tagged aligned RMSD has analytic pins for both height laws, energy, forces and all six virial components. [evidence](../../python/tests/test_bias.py) [evidence](../../tests/cpu/bias/test_metadynamics_1d.cpp) CPU periodic torsions include analytic force and virial pins. [evidence](../../python/tests/test_metadynamics_1d.py) History export and restart preserve deposited heights and the production clock for distances, angles and dihedrals. |
| REST2 solute tempering | ✓ | ○ | [evidence](../../tests/cpu/path/test_rest2.cpp) [evidence](../../python/tests/test_rest2.py) |
| Multi-CV well-tempered metaD | ✓ | ○ | `Metadynamics` [evidence](../../python/tests/test_metadynamics.py) |
| T-REMD | ✓ | ○ | Python Remd with BondHarmonic, cold-slot geometry and exchange counters. Analytic dimer pins. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/replica-exchange) Python Remd combines LJCut and harmonic bonds with per-slot neighbor lists, explicit continuation and detached slot Frames. Analytic dimer pins. [evidence](../../python/tests/test_remd.py) [evidence](../../python/tests/test_replica_snapshots.py) |
| H-REMD (λ ladder) | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/replica-exchange) [evidence](../../python/tests/test_hremd_soft.py) [evidence](../../python/tests/test_replica_snapshots.py) |
| Multi-walker / OPES / ABF | ◐ | ○ | Single-rank [distance ABF](../../tests/cpu/bias/test_abf.cpp) and [fixed-width 1D OPES](../../python/tests/test_opes_1d.py) have analytic pins. Multi-walker sampling remains open. |

## 3. Free energy

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Soft-core λ TI (`dU/dλ`) | ✓ | ○ | Primitive, not multi-window campaign Per-sample soft-core energy and coupling derivative records across windows. Quadrature is external. [evidence](../../python/tests/test_ti_window_records.py) |
| FEP (same soft-core path) | ✓ | ✓ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/sampling/free-energy) |
| WHAM (multi-window) | ○ | ○ | Needs a molpy WHAM solver; umbrella regression carries a smoke WHAM only |
| Widom insertion | ✓ | ◐ | Snapshots in reduced LJ units on CPU and CUDA (`Widom.sample`); end-of-step observer on CPU only. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/metropolis/widom_snapshot.py) |
| Widom insertion in LJ mixtures | ✓ | ○ | Explicit probe–host rows and per-site insertion energies, forces and weights on snapshots. [evidence](../../python/tests/test_widom.py) |
| Bidirectional endpoint work records | ✓ | ✓ | Two fixed-topology Evaluate instances, signed work pinned to OpenMM Reference and the harmonic oscillator partition function |
| Nonequilibrium switching work | ✓ | ○ | [evidence](../../python/tests/test_perturbation.py) |
| MBAR / absolute solvation / BAR campaigns | ◐ | ○ | Two-leg direct-cutoff solvation window measurements. Estimation remains external. [evidence](../../python/tests/test_solvation_windows.py) [evidence](../../python/tests/test_reduced_potentials.py) |
