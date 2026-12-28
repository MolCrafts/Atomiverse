# Force Fields

Tutorial: [Many-body potentials](../tutorial/ch16-many-body-potentials.md) · [classical MD](../tutorial/ch10-classical-md.md).

MD machinery (neighbor lists, DD, halo, PME, specials, virial) is
LAMMPS-shaped. CPU supports GAFF plus EAM/SW; CUDA supports the harmonic
bond/angle and polynomial-torsion GAFF subset on one GPU, plus the
Kremer–Grest FENE bond and cosine angle. Legend:
[Roadmap index](index.md).

**⚡** — only LJ 12-6 (CPU xsimd + CUDA OpenMM tile engine vs LAMMPS/Kokkos).

A molpy GAFF/GAFF2 force field runs from Python through
`atomiverse.forcefield.compile` — one molpy style to one evaluator: `lj/cut` →
per-type `PairLJCut`, `coul/cut` → `PairCoulCut` (special weights, stated
Coulomb constant), harmonic bond/angle, periodic / charmm torsions as
`DihedralCharmm` rows, `ImproperCvff` / `ImproperHarmonic`; CPU. The PCFF+ compiler pairs `lj/class2` and `coul/long/pme` with explicit
PPPM accuracy and order.

Python `Evaluate.set_evaluator` accepts Born, harmonic bonds and angles,
cosine angles, multi/harmonic torsions and fused LJ plus screened Coulomb
on CPU and CUDA. With `ATV_BUILD_KSPACE`, pair the screened term with PME
or ik PPPM at the same alpha. The [LAMMPS single points](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/evaluate-mirrors/REFERENCE.md)
cover energy, Cartesian forces and all six virial components, including
independent LJ and Coulomb shell weights.

Molecular GAFF/GAFF2 parameterization has a separate
[scientific benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/forcefield/README.md), using native
Atomiverse AM1 charges and molpy typing against live AmberTools. Its scope is
fixed-geometry closed-shell molecules and parameter-level comparisons; these
checks do not qualify geometry optimization, force evaluation or dynamics.

<!-- benchmark-evidence:start -->

No source-qualified parameterization campaign has been recorded here. Local
accuracy and timing results remain provisional until the declared coverage and
build provenance pass the scientific benchmark policy.

<!-- benchmark-evidence:end -->

Per-atom identity is two Frame columns, one meaning each (LAMMPS semantics):
the force-field type `kAtom_type` (molpy `atoms.type_id`, LAMMPS data
`Atoms` type) keys every per-type table, and the species
`kAtom_atomic_number` (molpy `atoms.atomic_number`, Z, 0 = no element) keys
every element lookup. Coarse-grained models carry types only; no table keys
on Z. See `docs/developer/frame-architecture.md` §1.

The PCFF+ identity bridge preserves the ordered endpoints of all four topology
kinds and the three bond-graph shells on CPU and single-GPU CUDA. Numeric
LAMMPS atom types and file IDs survive import without species. Unit coverage
includes `MolpyExchange.NoncontiguousTagEndpoints`,
`MolpyExchange.UnresolvedEndpointThrows`, `CudaTransfer.OrderedImproperRows`
and `test_numeric_lammps_types_without_species`. For system 27589, CPU and
GH200 import reproduced all 5,089 bonds, 8,061 angles, 9,495 dihedrals and
3,677 impropers by ordered file ID. Spatially partitioned CUDA runs refuse
improper topology. The CPU class2 bond, angle, dihedral and improper retain the original numeric topology type IDs.

## 1. Bonded

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Harmonic bond / angle | ✓ | ✓ | CPU harmonic bonds retain K r₀² with zero force and virial at coincidence, including zero-rest tethers. [LAMMPS reference](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/bond-harmonic-coincident-zero-rest/REFERENCE.md) CPU harmonic bonds check equal table lengths at construction and raw type bounds collectively before evaluation. Both backends support sparse angle types and periodic legs with the LAMMPS sine floor. [evidence](../../regressions/forcefield/harmonic-angle-proof) CPU harmonic bonds preserve exact zero normal forces for unshifted planar displacements in tilted cells. [evidence](../../regressions/forcefield/mic-structural-zero) CUDA matches the harmonic bond coincidence rule for both isolated and adjacent mixed-type bonds. |
| Fourier angle | ✓ | ✓ | Local Evaluate and MD with per-type K, C0, C1 and C2, including straight angles. [LAMMPS reference](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/angle-fourier/REFERENCE.md) Local Evaluate and MD with per-type K, C0, C1 and C2, including straight angles. Single GPU, one angle style per CUDA MD run. |
| FENE bond | ✓ | ✓ | Pure `BondFene` uses the shared law in `core/fene.h`. The LAMMPS pin sets ε=0 inside the WCA range. CUDA tests cover overstretch and untyped bonds. See also the FENE+WCA composition below. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) |
| Tabulated bond | ✓ | ○ | Linear lookup with independent energy and force tables in single-rank Evaluate and MD. [evidence](../../regressions/forcefield/bond-table) |
| Tabulated angle | ✓ | ○ | Linear and spline lookup of independent energy and signed angular force in single-rank Evaluate and MD. [evidence](../../regressions/forcefield/angle-table) |
| Tabulated dihedral | ✓ | ○ | Periodic linear energy and torque tables, including centered grid differences with NOF. [evidence](../../regressions/forcefield/dihedral-table) Periodic linear and cubic energy and torque tables with optional NOF. |
| Expanded FENE bond (fene/expand) | ✓ | ✓ | BondFeneExpand in local Evaluate and MD. Both spring and repulsive core use the signed offset. [evidence](../../regressions/forcefield/bond-fene-expand) |
| Morse bond | ✓ | ○ | Single-rank BondMorse in Evaluate and MD, including Python. [LAMMPS pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/bond-morse/REFERENCE.md) |
| Cosine angle (Kremer–Grest bending) | ✓ | ✓ | `AngleCosine` evaluates K(1+cos θ). C++ and Python match the acute and obtuse LAMMPS pins in FP64, including the small center force in `cosine-obtuse`. Python Evaluate also matches the two-type chain. CUDA MD accepts one angle style per run. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) |
| Squared cosine angle (cosine/squared) | ✓ | ✓ | `AngleCosineSquared` uses per-type K and equilibrium angles in radians for local Evaluate and MD. [Nine LAMMPS cases](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/angle-cosine-squared/REFERENCE.md) |
| CHARMM angle with Urey–Bradley coupling | ✓ | ✓ | Local Evaluate and MD with zero-based type tables, including Urey–Bradley endpoint forces and virials. [evidence](../../regressions/forcefield/angle-charmm) |
| Multi/harmonic torsion (RB) | ✓ | ✓ | `DihedralMultiHarmonic` [evidence](../../regressions/forcefield/rb-proof) |
| CHARMM torsion | ✓ | ✓ | `DihedralCharmm` matches LAMMPS on reflected geometries with a 37° phase. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) C++ and Python `DihedralCharmm` support per-type weights and cutoff-free LJ14 and Coulomb in local Evaluate and MD with a complete frame (single GPU). Exclude ordinary 1–4 interactions. Register weighted torsions directly. The compiler rejects explicit weights. [Weighted LAMMPS pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-weighted-14/REFERENCE.md) |
| Fourier torsion (Amber/GAFF multi-term) | ✓ | ✓ | `DihedralFourier` with multiple terms per type, local Python MD and Evaluate (single GPU on CUDA) |
| Harmonic improper | ✓ | ✓ | `ImproperHarmonic` uses signed χ and unwrapped displacement, local Python MD and Evaluate (single GPU on CUDA) |
| CVFF improper (Amber/GAFF) | ✓ | ✓ | `ImproperCvff` with either sign, local Python MD and Evaluate (single GPU on CUDA). C++ Evaluate also covers the near-planar CVFF 8 virial (`regressions/forcefield/small-force-resolution`). [Four-style LAMMPS pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/gaff/REFERENCE.md#lammps-22-jul-2025-four-atom-references) |
| Class2 quartic bond and angle, BondBond and BondAngle | ✓ | ✓ | `ATV_BUILD_CLASS2` enables `BondClass2` and `AngleClass2`. Each cross term has its own pair of reference lengths and contributes to the angle energy and virial. CUDA (C++, single GPU) runs the same laws. [27589 isolated terms](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#bond-and-angle-single-points), [CUDA bonded](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#cuda-bonded-terms) |
| Class2 dihedral with all five cross groups | ✓ | ✓ | `DihedralClass2` uses signed phases and ordered end references. All terms contribute to `energy_dihedral`. CUDA (C++, single GPU) runs the same laws. [27589 and the four-atom BondBond13 pin](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#dihedral-single-points), [CUDA bonded](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#cuda-bonded-terms) |
| Class2 improper with AngleAngle | ✓ | ✓ | `ImproperClass2` averages the three Wilson out-of-plane angles (central atom second) and adds the AngleAngle coupling; rows with only AngleAngle evaluate. CUDA (C++, single GPU) runs the same laws. The complete CPU PCFF+ single point on 27589 matches LAMMPS term by term. [27589 improper and full single point](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#improper-and-complete-single-points), [CUDA bonded](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#cuda-bonded-terms) |
| OPLS / CMAP improper | ○ | ○ | |
| OPLS torsion | ✓ | ✓ | Python `forcefield.compile` uses molpy to translate the four amplitudes to `DihedralMultiHarmonic` on both backends, including the constant energy offset. The pins exercise each harmonic and a signed mixture. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) |

Per-term energies: every force-field style adds its energy to the total and
to its LAMMPS thermo term on both backends — `energy_pair` (pair styles,
LJ tail, Ewald/PME/PPPM self, reciprocal and background), `energy_bond`,
`energy_angle`, `energy_dihedral`, `energy_improper` — so `cuda::to_cpu` and
the recorders report the CPU breakdown (CUDA `cuda::EnergyTerm`,
`tests/cuda/potentials/test_potentials_energy_terms.cu`). Not on the `cuda::MultiGpu`
stack, which reduces the total only.

## 2. Nonbonded

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PCFF+ LJ 9-6 / long-range Coulomb | ✓ | ✓ | [Four-atom LAMMPS pin with independent shell weights](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#four-atom-screened-walk). `ATV_BUILD_CLASS2` enables `PairLJClass2CoulLong` on both backends (CUDA: C++, single GPU). Sixthpower mixing, explicit IJ overrides, separate LJ and Coulomb special weights and volume-dependent LJ tails. Python couples the pair to PPPM with `ATV_BUILD_KSPACE`. [27589 pair-only LAMMPS reference](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md), [CUDA pair](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#cuda-pair) |
| LJ 12-6 | ⚡ | ⚡ | ⚡ = the single-type path. Per-type table on both backends (`PairLJCut(std::vector<LJTypeCoeff>, cutoff)`): LAMMPS `init_one` completion in `core/lj_type_table.h` (geometric ε, arithmetic σ and cutoff, explicit rows override, per-pair cutoffs, type without diagonal = no LJ site). Both backends shift energy at each pair's cutoff by default. Both accept `set_energy_shift(false)` or Python `energy_shift=False` ([LAMMPS shift comparison](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/lj-cut/REFERENCE.md)). Evidence for the CPU scalar loop and CUDA device-table tile includes analytic unit tests plus the LAMMPS single point `regressions/forcefield/cg-electrolyte`. `set_type_coeff` (add/override one row) and `set_tail_correction` (LAMMPS `pair_modify tail yes`, each pair at its own cutoff; CUDA: counts at build, volume read on the device, single GPU) on both backends. Special bonds: fractional 1-2/1-3/1-4 scales on both backends (CUDA: weights ≠ 1 leave the tiles, a sparse exception pass applies w · (LJ − offset + r⁻⁴) inside the pair cutoffs; fractional weights need a single GPU). Kokkos ◐: `ATV::kokkos::PairLJCut` on `Kokkos::Serial` only — not multi-type, not special_bonds, not an MD step |
| r⁻⁴ attraction (force-shifted) | ✓ | ✓ | `set_r4_attraction` adds a force-shifted term to typed `PairLJCut` and `PairLJCutCoulLong`. LAMMPS Lepton pins for `PairLJCut` isolate the cutoff, type selection and excluded, fractional and full LJ weights in each of the first three bonded shells. Fractional CUDA weights require a single GPU. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) |
| Buckingham / Morse | ✓ | ✓ | Single-type evaluators shifted at the physical cutoff, available through C++ and Python MD and Evaluate. The radial LAMMPS pins in `regressions/forcefield/radial/REFERENCE.md` cover energy, tag-ordered forces and six virials through C++ Evaluate. |
| Born (Fumi–Tosi) | ✓ | ✓ | `PairBorn` supports cutoff energy shifting (default on) and homogeneous tails. LAMMPS pins cover separate shift and tail settings, two volumes and unequal type populations. CUDA uses cluster tiles and supports tails on a single GPU. Curvature is checked separately against CPU in `test_cuda_nacl_terms`. [C++ and Python Evaluate pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/charmm-public-proof/REFERENCE.md) |
| WCA / Yukawa | ✓ | ✓ | C++ and Python MD and Evaluate on CPU and CUDA. Radial pins for LJ cut and shifted at its minimum and shifted Yukawa, including periodic images and cutoff checks. |
| Implicit TIP4P, cutoff LJ and Coulomb | ✓ | ✓ | C++ `Evaluate` with `PairLJCutTip4pCut`. [LAMMPS water dimers](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/tip4p-cut/REFERENCE.md) cover periodic M sites, distinct cutoffs, excluded and fractional shells, forces and six virials. Python exposes `av.PairLJCutTip4pCut` for local CPU `av.Evaluate`. |
| Implicit TIP4P with screened Coulomb and ik PPPM | ✓ | ○ | [evidence](../../regressions/longrange/tip4p-long) |
| FENE+WCA | ✓ | ✓ | In C++ and Python MD and Evaluate, compose `BondFene` with `PairWCA` on all neighbors, including bonded pairs exactly once. The radial trimer pin uses LAMMPS `bond_style fene` and `special_bonds fene`. |
| DPD | ✓ | ✓ | C++ accepts a symmetric amplitude matrix indexed by force-field type; Python accepts one amplitude. Ordinary pairs in C++ and Python MD and Evaluate on CPU and one GPU. Tag permutations preserve the scalar forces. LAMMPS 20250722 dimer pins cover energy, forces, drag, the conservative virial, the cross term of two types and the near-contact threshold in `regressions/forcefield/dpd/REFERENCE.md`. |
| Soft-core LJ / Coulomb | ✓ | ✓ | C++ and local Python MD and Evaluate use the one-leg Beutler map with the hard cutoff shift. Python `LJSoft` and `CoulSoft` expose writable `lambda_` between runs and `dU_dlambda()` after successful retrieval. Radial Lepton pins cover energies, forces, virials and analytic `dU_dlambda()` at five λ values for powers 1 and 2. |
| Cut Coulomb | ✓ | ✓ | `PairCoulCut` and Python `CoulCut`. The [standalone LAMMPS cases](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/coulomb-special/REFERENCE.md) cover the default constant and an explicit constant for dielectric 2. The [Python replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/coulomb-special/REFERENCE.md#python-replay) checks energy, forces and all six virials. |
| Cut Coulomb special weights | ✓ | ✓ | Independent 1–2, 1–3 and 1–4 weights, including exclusions and periodic images. Both evaluator orders match the composed pin. |
| Screened Coulomb special weights | ✓ | ✓ | `CoulLong` subtracts the unweighted fraction of bare Coulomb inside the cutoff. The `long` records include direct Ewald. CUDA uses the Frame shell list on a single GPU. |
| Screened Coulomb weights in Python | ✓ | ✓ | `CoulLong(alpha, cutoff, s12=1, s13=1, s14=1)` in [Evaluate and MD with direct Ewald](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/coulomb-special/REFERENCE.md#python-replay). Task component 17 carries the same weights for replay with PME. |
| Fused LJ + screened Coulomb | ✓ | ✓ | [Four-atom LAMMPS pin with independent shell weights](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/pcff-nemd/REFERENCE.md#four-atom-screened-walk). `PairLJCutCoulLong(std::vector<LJTypeCoeff>, alpha, cutoff)`, same API and defaults on both backends: typed `init_one` table with per-pair LJ cutoffs (Coulomb at the global cutoff), `set_special_bonds` LJ/Coulomb weights (default Amber), `set_energy_shift` (default on), r⁻⁴ term, `set_type_coeff`, LJ tail correction (`set_tail_correction`, per-pair cutoffs; CUDA reads the volume on the device). erfc(αr) is analytic on both backends (CPU: vectorized fdlibm erfc, `cpu/potentials/ewald_erfc.h`, xsimd; CUDA: erfcx·e^{−x²}); no tabulated mode. CUDA: per-atom Lorentz–Berthelot tile when the table is pure LB at one cutoff (OpenMM-benchmarked path), device-table tile otherwise; pairs whose nearest graph shell has weights ≠ (1, 1) go to a sparse exception pass with the LAMMPS cutoffs (LJ inside the pair's LJ cutoff, the Ewald exclusion correction inside the Coulomb cutoff only, like the CPU neighbor list); single GPU. LAMMPS single point (CG polymer electrolyte, typed LJ + r⁻⁴ + PPPM + FENE + cosine): `regressions/forcefield/cg-electrolyte`. Task wire ID 36 (CPU launcher, tail flag on the wire) and Python on both backends. `set_force_switch(r1)` (GROMACS `vdw-modifier = force-switch`, per-pair LJ cutoffs, bonded pairs unswitched; [analytic boundary stencils, typed chain and charged listed-pair replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/lj-force-switch/REFERENCE.md); task wire carries r1; CUDA uses typed tiles and sends every listed pair to the exception pass, including unit-weight tiers) |
| ZBL screened nuclear repulsion | ✓ | ○ | [evidence](../../regressions/forcefield/zbl) |
| Open-z point-charge Ewald | ✓ | ✓ | C++ and Python `Evaluate` and fixed-cell velocity-Verlet `MD` with `Ewald2D` on one rank (half list) or one GPU (cluster tiles). Neutral orthorhombic slabs, periodic in xy. [Parry energy, forces and six virials](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/longrange/ewald-2d/REFERENCE.md). |
| Expanded Lennard-Jones (lj/expand) | ✓ | ○ | Single-type PairLJExpand in local Evaluate and MD. LAMMPS 20250722 energy, forces and physical virials. [evidence](../../regressions/forcefield/lj-expand) |
| Direct Ewald / PME / SPME | ✓ | ✓ | SPME = Essmann; neutralizing background energy and virial on both backends. CUDA PME and Ewald: single GPU, fixed atom set and mesh / mode set, changing cell (NPT/deform) with six-component virial. Direct Ewald `KSpaceEwald` (FFT-free, every build) is in Python (`longrange.KSpaceEwald(alpha, accuracy)`, local runs; Madelung test to 1e-6) and, with `CoulLong`, supplies the Coulomb curvature for the configurational temperature (CPU; slab and spatial decomposition refused); PME / PPPM do not supply this curvature. CPU Python Evaluate matches LAMMPS 20250722 within 1e-8 relative for direct Ewald energy, forces and six virials in neutral and charged 3D cells after including the background in charged diagonal virials. [evidence](../../regressions/longrange/ewald) CPU Python Evaluate and zero-step MD with CoulLong and KSpacePME match [LAMMPS direct Ewald](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/longrange/ewald-pme/REFERENCE.md#periodic-python-replay) for energy, forces and six virials. [evidence](../../regressions/longrange/ewald-pme) The same Python PME replay checks FP64 CUDA against LAMMPS and CPU with `--cuda`. Direct Ewald on one GPU uses a fixed atom set and charges. Python Evaluate checks FP64 energy, forces and six virials against CPU and LAMMPS with --cuda. |
| Fixed Morse wall (wall/morse) | ✓ | ○ | Single-rank FixWallMorse in Evaluate and MD. LAMMPS 20250722 verifies energy, forces, signed reactions and virial. [evidence](../../regressions/forcefield/wall-morse) |
| PPPM (Hockney–Eastwood, ik) | ✓ | ✓ | [Single-rank C++ replay](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/longrange/pppm/REFERENCE.md#single-rank-ik-pppm) covers 70 inputs through Evaluate and MD plus a deforming cell. Both backends match LAMMPS energy and forces within 1e-8 relative. With FP64 residual force accumulation, CUDA matches CPU within 1e-9 relative in energy, every force component and all six virial components. `KSpacePPPM`, LAMMPS `compute_gf_ik(_triclinic)`; general triclinic cell, tables follow the cell revision, six-component virial. The CPU MD launcher transmits alpha, spline order, and explicit mesh or target spacing (wire ID 45). CPU: rock-salt Madelung pin (`regressions/longrange/pppm`), unit and MPI parity tests. CUDA `KSpacePPPM` (Python MD and Evaluate) shares the PME cuFFT path (its own spread / gather stencil); CUDA unit test: energy, forces and six-component virial vs direct Ewald (1e-12) on a 12-ion orthorhombic and triclinic cell, neutral and net-charged. Both backends spread and gather on LAMMPS's centred stencil (`particle_map` / `make_rho` / `fieldforce_ik`, `core/pppm_ik.h`; CPU brick ghosts per `Grid3d::ghost_grid`), choose the mesh by LAMMPS `factorable` (2, 3, 5) and default to order 6; an explicit mesh (`kspace_modify mesh`) and `KSpacePPPM::from_accuracy` (LAMMPS `PPPM::init`: `set_grid_global`, `estimate_ik_error`, `adjust_gewald`, `final_accuracy`, ported once in `core/pppm_accuracy.h`) on both backends and in Python (`KSpacePPPM.from_accuracy(frame, accuracy, cutoff, order=6, alpha=None, mesh=None)`); chosen α / mesh / estimate equal LAMMPS's printout (`tests/core/test_pppm_accuracy.cpp`). The r2c/c2r ik field, energy and virial fold each mode with its conjugate partner (`pppm_half_mode`), so even meshes reproduce LAMMPS's full complex `poisson_ik` (the Nyquist-index derivative cancels as in its real part); the triclinic alias bound uses LAMMPS `lamda2xT`'s \|tilt\|. CPU brick ghosts include LAMMPS `set_distance(0.5·skin)` from the neighbor skin the Runtime publishes (`Context::md.neighbor_skin`). Unit tests against a literal LAMMPS `make_rho` / `poisson_ik` / `fieldforce_ik` reference (energy, forces, six-component virial) for orders 3–7 on odd and even meshes on both backends, MPI brick-vs-replicated parity for orders 3–7 and for an owned atom 2 cells past its cut. LAMMPS single point `regressions/forcefield/cg-electrolyte` (CPU and CUDA, orders 5, 6, 7): k-space equal to LAMMPS `pppm` up to its truncated 4π = 12.5663706 (6e-9 energy, 1.1e-9 force and virial) at every order tested. The CPU Python replay covers 70 requests through Evaluate and continuing MD. For the two order-5 boundary requests, Atomiverse raises the mesh from 5³ to 6³, so the replay uses independent LAMMPS 6³ pins. Energy and forces agree with LAMMPS 20250722 within 1e-8 relative, including four live cell snapshots. The 46,656-ion CPU replay separates analytic CoulLong from the native table-free approximation and checks real, reciprocal and total energies, forces and virials. [evidence](../../regressions/longrange/coul-long-real) |
| Gaussian-charge Coulomb | ✓ | ✓ | `PairGaussianCoul` with per-type widths, hard cutoff and optional self energy. CUDA uses single-device cluster tiles (E2 fixed-charge pins) |
| Steele 10-4-3 wall | ✓ | ✓ | `FixWallLJ1043` · CPU and CUDA Evaluate match LAMMPS 20250722 on all six faces, including the cutoff |
| Fixed LJ 9-3 and 12-6 walls | ✓ | ✓ | C++ `FixWallLJ93` and `FixWallLJ126` in Evaluate and MD. [LAMMPS 20250722](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/wall-lj/REFERENCE.md) covers all six faces, cutoff exclusion, normal virial and single-rank wall reactions. CPU Python exposes both faces and their reactions through `atomiverse.md` with Evaluate and MD. |
| Linear tabulated pair (table linear) | ✓ | ○ | Independent energy and radial force samples with explicit type pairs and special-bond weights. [evidence](../../regressions/forcefield/pair-table) |
| Periodic FMM as MD KSpace | ✓ | ○ | Open-boundary FMM math ✓ (powers CFMM-J); not MD drop-in Neutral fixed orthorhombic cells on one rank. PeriodicFMM supplies energy, forces and six virials in Evaluate and MD. [evidence](../../regressions/longrange/periodic-fmm) |
| Damped shifted force Coulomb | ✓ | ✓ | C++ `PairCoulDSF` with polynomial screening, self energy and special weights. [LAMMPS Evaluate cases](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/damped-coulomb/REFERENCE.md) CPU Python supports local Evaluate, MD and Minimize. CUDA Python supports local Evaluate and MD. Both drivers match the LAMMPS pins on both backends. |
| Mie (mie/cut) | ✓ | ✓ | Local MD and Evaluate with scalar and mixed typed Mie coefficients, pair cutoffs and optional shifts. [evidence](../../regressions/forcefield/mie-cut) |
| Wolf Coulomb | ✓ | ✓ | C++ `PairCoulWolf` with independent energy and force shifts, self energy and special weights. [LAMMPS Evaluate cases](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/forcefield/damped-coulomb/REFERENCE.md) CPU Python supports local Evaluate, MD and Minimize. CUDA Python supports local Evaluate and MD. Both drivers match the LAMMPS pins on both backends. |
| Reaction-field | ○ | ○ | |
| LJ-PME | ✓ | ✓ | C++ `PairLJPME`, single rank or single GPU, fixed mesh and atom set. FP64 CUDA matched CPU within 1e-9 relative (1e-12 absolute at zero). Evaluate and deforming orthorhombic MD matched LAMMPS 20250722 dispersion PPPM for energy, forces and six virials. Full and split pins with geometric, arithmetic and explicit mixing in `regressions/longrange/lj-pme`. Python CPU PairLJPME in Evaluate and local MD replays all 15 LAMMPS 20250722 records and the deforming cell. The paired Python replay also verifies CUDA on all 15 records and the same MD trajectory, including box lengths and tag-ordered coordinates. |

## 3. Polarizable

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PIM induced dipoles (SCF) | ✓ | ✓ | [Thole and Tang–Toennies damping](electrodes.md#3-polarizable-coupling) |
| Extended-Lagrangian dipoles | ✓ | ○ | |
| QEq fluctuating charge | ✓ | ✓ | LAMMPS 22 Jul 2025 `fix qeq/point` + `coul/cut`, static and moving H₂CO. CPU PCG uses a covering half list (dense Cholesky otherwise), single-GPU PCG the full geometric list. Both replays use unshifted `PairCoulCut`. |
| Drude / AMOEBA | ○ | ○ | |

## 4. Many-body / reactive

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| EAM | ✓ | ○ | MPI; ghost-of-ghost halo |
| Stillinger–Weber | ✓ | ◐ | Si and GaN, with or without angular terms. MPI tested for Si. See `regressions/forcefield/sw/REFERENCE.md`. CPU Python Evaluate supports both tables and angular settings. |
| MEAM / ReaxFF / AIREBO | ○ | ○ |  |
| Tersoff | ✓ | ○ | Original style with ordered triples and radial shift through Evaluate in metal units. [evidence](../../regressions/forcefield/tersoff) |

## 5. Coarse-grained / ML

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| MARTINI / SDK / IBI / … | ○ | ○ | |
| SDK 9-6 (lj/spica lj9_6) | ✓ | ○ | Explicit 9–6 pair tables, energy shifts and special weights in local MD and Evaluate. Other nonbonded powers remain open. See SDK angle for bonded repulsion. [evidence](../../regressions/forcefield/sdk-pair) |
| SDK angle (SPICA) | ✓ | ○ | Local MD and Evaluate with typed 9–6, 12–4, 12–5 and 12–6 endpoint repulsion and a global repscale switch. [evidence](../../regressions/forcefield/sdk-angle) |
| ML potentials (ANI, MACE, DeepMD, …) | ○ | ○ | Entire catalogue ○ |
