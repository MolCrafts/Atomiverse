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
| Translation rollback with shifted PairLJCut | ✓ | ✓ | Periodic images, energy, forces and virial after rejected neighbor rebuilds. See `regressions/mc/metropolis/nvt_transaction/`. |
| NPT-MC | ✓ | ○ | [evidence](../../regressions/mc/metropolis) |
| GCMC (μVT) | ✓ | ○ | Single insertable species [evidence](../../regressions/mc/metropolis/gcmc_population.py) |
| Continuous-time kMC | ✓ | ✓ | Direct scheduler, user-supplied rates, discrete-state model [evidence](../../regressions/mc/kmc-clock-proof) Fixed StateTransitions and LinearKineticSolver on CUDA, including absorbing states and independent chains |
| Weighted mover composition | ✓ | ○ | One fixed-weight draw per trial, including nested selectors |
| Local polymer rotations, pivot, reptation | ✓ | ○ | Tag-selected paths, ordinary reptation uses linear homopolymers (pivot geometry and acceptance) [evidence](../../regressions/mc/polymer-pivot-proof) |
| CBMC / fixed-endpoint CBMC | ✓ | ○ | [evidence](../../regressions/mc/cbmc) Flexible paths with stationary branches or rigid translations of singly attached trees. Both modes score complete trial frames on one rank. |
| ConRot / parallel rotation | ✓ | ○ | Reversible local closure branch with Jacobian correction verified by analytic determinants and public MC rollback. [evidence](../../regressions/mc/metropolis/local_closure) Uniform sampling of isolated roots with reverse counts and Jacobians. The default local mode retains its reversible branch. [evidence](../../regressions/mc/metropolis/complete_closure) |
| Intra-chain / inter-chain concerted rotation for semicrystalline interphases | ○ | ○ | Requires a defined topology and interphase ensemble |
| Generalized reptation | ✓ | ○ | Variable-length linear homopolymers with uniform bonds and optional bending angles of one type at every interior bead [evidence](../../regressions/mc/generalized-reptation) |
| Atom identity exchange | ◐ | ○ | Fixed-composition site swaps between unbonded particles and between terminals with equal bond types on one center. Neither site may enter higher-order terms. [evidence](../../regressions/mc/metropolis/identity_exchange) |
| Gibbs | ○ | ○ |  |
| Wang–Landau density of states | ✓ | ○ | Fixed volume and population, uniform bins, three-site exchange with minimum stage growth [evidence](../../regressions/mc/wang-landau) |

## 2. Enhanced sampling

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Umbrella (Distance / Angle) | ✓ | ✓ | `HarmonicBias` with periodic OpenMM energy, force and virial pins |
| Python harmonic windows (distance, angle and signed torsion) | ✓ | ○ | Tag-based Evaluate and MD with OpenMM pins in regressions/sampling/umbrella. |
| Python harmonic window for aligned RMSD | ✓ | ○ | Tagged reference Frame in Evaluate and MD. OpenMM pins in regressions/sampling/rmsd. |
| Umbrella (Dihedral) | ✓ | ✓ | `HarmonicBias` with signed OpenMM torsion pins including planar and branch-cut cases |
| Umbrella (aligned RMSD) | ✓ | ✓ | Single rank, fixed reference tags and whole Cartesian coordinates. C++ `Evaluate` and sorted MD continuation report energy, forces and all six virial components. OpenMM pins in `regressions/sampling/rmsd/`. |
| Well-tempered metaD (1D) | ✓ | ○ | Single-rank Metadynamics1D with analytic distance pins for constant and well-tempered hills, energies and forces through Python and C++ MD. [evidence](../../regressions/sampling/metadynamics) |
| REST2 solute tempering | ✓ | ○ | [evidence](../../regressions/path/rest2) |
| Multi-CV well-tempered metaD | ✓ | ○ | `Metadynamics` |
| T-REMD | ✓ | ○ | Python Remd with BondHarmonic, cold-slot geometry and exchange counters. Analytic dimer pins in regressions/path/replica-exchange/. [evidence](../../regressions/path/replica-exchange) |
| H-REMD (λ ladder) | ✓ | ○ | [evidence](../../regressions/path/replica-exchange) |
| Multi-walker / OPES / ABF / REST2 | ○ | ○ | Multi-walker, OPES and ABF remain open. REST2 is tracked separately above. |

## 3. Free energy

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Soft-core λ TI (`dU/dλ`) | ✓ | ○ | Primitive, not multi-window campaign |
| FEP (same soft-core path) | ✓ | ✓ | [evidence](../../regressions/sampling/free-energy) |
| WHAM (multi-window) | ○ | ○ | Needs a molpy WHAM solver; umbrella regression carries a smoke WHAM only |
| Widom insertion | ✓ | ◐ | Observer / snapshot estimator (Python snapshots use reduced LJ units) [evidence](../../regressions/mc/metropolis/widom_snapshot.py) Reduced LJ snapshots on CPU and CUDA via Widom.sample. End-of-step observer on CPU only. |
| Bidirectional endpoint work records | ✓ | ✓ | Two fixed-topology Evaluate instances, signed work pinned to OpenMM Reference and the harmonic oscillator partition function |
| MBAR / absolute solvation / BAR campaigns | ○ | ○ | |
