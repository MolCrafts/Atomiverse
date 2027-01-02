# Semiempirical and Tight-Binding Methods

Tutorial: [Semiempirical models](../tutorial/ch17-semiempirical-am1.md).

CPU AM1/RM1/MNDO/PM3 provide molecular closed-shell energy, charges, heat of
formation and analytic forces. Native CUDA versions of all four methods
pass external E/q/ΔHf/full-force and CPU comparisons for neutral closed-shell
CHNO molecules in FP64. CUDA Evaluate, short BOMD and three-step steepest-descent
composition are verified within the limits below. This is a method-by-method
implementation, not complete AmberTools SQM feature or input-file compatibility. Oracles:
**OpenMOPAC** (neutral NDDO), **AmberTools SQM 26.0** (MNDO and PM3 ions), **DFTB+** 24.1 (DFTB), **xtb 6.7.1** (GFN/IPEA). Legend: [Roadmap index](index.md).

## 1. NDDO

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| AM1 | ✓ | ✓ | CPU molecular closed-shell E/q/ΔHf/analytic F; CUDA E/q/ΔHf/analytic F for neutral CHNO in FP64 (see NDDO UHF below). Broader existing CPU s/p coverage is retained; external full-force pins cover CHNO |
| RM1 | ✓ | ✓ | CPU molecular closed-shell E/q/ΔHf/analytic F; shipped table is H/C/N/O/P/S, not all published RM1 elements. CUDA E/q/ΔHf/analytic F is neutral closed-shell CHNO FP64 only |
| Molecular NDDO SCF convergence | ✓ | ✓ | AM1/RM1/MNDO/PM3 on neutral closed-shell CHNO. CUDA FP64 uses a conditional graph with one terminal metrics read per SCF loop. Twelve OpenMOPAC 23.2.5 fixtures check energy, charges, heat of formation, forces and the first successful iteration budget on each backend. Setup, publication and parent-driver synchronization remain separate. |
| NDDO molecular neighbor coverage | ✓ | ○ | Full molecular rows for the core Hamiltonian, direct and cached Fock builds and analytic pair forces in AM1, RM1, MNDO and PM3. [evidence](../../tests/cpu/semiempirical/test_nddo_method.cpp) |
| NDDO one-center primitives | ✓ | ✓ | CHNO AM1/RM1 FP64: shared parameters, Hcore/Fock, charges and electronic-energy reduction; primitive checks and complete `semiempirical/am1` external/CPU comparisons pass on GH200. Native SCF SE-only linkage passes without HF/PW/GPW/MD/Minimize |
| NDDO molecular dipole | ✓ | ✓ | AM1, RM1, MNDO and PM3. Cartesian components and magnitude in Debye from the converged s,p density. [OpenMOPAC 23.2.5 checks](https://github.com/MolCrafts/Atomiverse/blob/0bc526dbfb73f9978fc02b88d127efde8ec68c8b/tests/cpu/semiempirical/internal/test_nddo_dipole.cpp) on water, CO and ammonia. [evidence](../../tests/cuda/semiempirical/internal/test_nddo_dipole.cu) |
| NDDO molecular density matrices | ✓ | ○ | Spin-summed AO density for AM1, RM1, MNDO and PM3, plus alpha and beta for standalone unrestricted AM1. OpenMOPAC 23.2.5 AUX water and methyl radical densities. [evidence](../../integration/nddo_density.cpp) |
| NDDO two-center primitives | ✓ | ✓ | CHNO AM1/RM1 FP64: analytic-STO Hcore, core repulsion, ERI, direct Fock and analytic pair derivatives without a global ERI cache; CPU comparisons, GH200 memcheck and racecheck pass for these primitives. CUDA AM1, RM1, MNDO and PM3 require complete molecular neighbor rows for assembly and forces. [evidence](../../tests/cuda/semiempirical/internal/test_nddo_rows.cu) The CUDA solver caches pair integrals per geometry for unrestricted AM1 and for restricted systems with both occupied and virtual orbitals up to 512 orbitals total. These restricted solves refine the accepted basis and restart with a full eigensolve if necessary. [evidence](../../tests/cuda/semiempirical/internal/test_nddo_workspace.cu) |
| MNDO | ✓ | ✓ | `semiempirical/mndo`: Closed-shell CHNO energy, Mulliken charges, heat of formation and analytic forces. CPU supports neutral molecules and ions. CUDA supports neutral molecules only. [Ion evidence](https://github.com/MolCrafts/Atomiverse/blob/334e2cd883f3d4cee3553c96f538f4dca69cbc7b/tests/cpu/semiempirical/internal/test_nddo_solver.cpp#L78-L112) |
| PM3 | ✓ | ✓ | `semiempirical/pm3`: Closed-shell CHNO energy, Mulliken charges, heat of formation and analytic forces. CPU supports neutral molecules and ions. CUDA supports neutral molecules only. [Ion evidence](https://github.com/MolCrafts/Atomiverse/blob/334e2cd883f3d4cee3553c96f538f4dca69cbc7b/tests/cpu/semiempirical/internal/test_nddo_solver.cpp#L78-L112) |
| PDDG/PM3 | ✓ | ○ | Neutral closed-shell CHNO molecules. Fitted atomic reference energies, pairwise distance directed Gaussians, Mulliken charges and analytic forces. Original 2002 fit for neutral closed-shell CHNO. Supersedes the PDDG/PM3 entry in the grouped variants below. Total energy, heat of formation, Mulliken charges and analytic forces on water, ammonia and formamide against AmberTools 26.0 SQM. [evidence](../../tests/cpu/semiempirical/test_pddg_pm3.cpp) |
| PDDG/MNDO, PDDG/PM3, PDDG/PM3-08 | ○ | ○ | Method-specific fitted parameters, corrections and external E/q/full-force qualification remain open; base MNDO/PM3 acceptance does not cover these variants |
| PM3-CARB1 / ZNB / MAIS | ○ | ○ | No native variant-specific parameter/correction implementation or acceptance |
| AM1/d / MNDO/d | ○ | ○ | Required d-orbital parameter and integral/derivative paths remain open |
| PM6 / PM7 | ○ | ○ | No public method or validated parameter/gradient path |
| OM3 | ○ | ○ | **Blocked** — no OpenMOPAC primary surface |
| Nuclear forces (CHNO molecules) | ✓ | ✓ | `semiempirical/am1`, `semiempirical/mndo`, `semiempirical/pm3`: all four methods' distorted H₂O, tilted CO and NH₃ full vectors against executed OpenMOPAC 23.2.5 |
| Analytic integral-derivative forces | ✓ | ✓ | `semiempirical/am1`: analytic pair derivatives with independent CHNO force pins; broader s/p elements have derivative consistency tests only |
| Evaluate composition | ✓ | ✓ | Standalone/mounted E/q/F agreement, additive contributions and failure/retry; CUDA restricted to the molecular CHNO envelope |
| Standalone AM1 ions | ✓ | ✓ | Standalone calc_energy and calc_forces for molecular ions, including doublets. CUDA requires FP64 isolated CHNO with at most 32 orbitals. Mounted CUDA methods require neutral singlets. OpenMOPAC 23.2.5 for analytic overlaps and AmberTools SQM 19 for CPU STO-6G. [evidence](../../tests/cuda/semiempirical/internal/test_nddo_workspace.cu) |
| Short BOMD / steepest-descent composition | ✓ | ✓ | `semiempirical/am1`: both methods pass initial-force preparation, CUDA 2+2 versus 4 steps and CPU/CUDA four-step agreement at 0.01 fs; three SD steps lower energy, without a minimization-convergence claim |
| NVE energy conservation and time-step refinement | ✓ | ✓ | Each method case has `nddo-nve`: 10 fs distorted-water trajectories at 0.1/0.05 fs, sampled every 0.5 fs; external initial energy, absolute E+K deviation, approximately fourfold improvement and CPU/CUDA short-trajectory checks pass |
| Accepted electronic-history transactions | ✓ | ✓ | CPU/CUDA AM1/RM1 actual Armijo accept/reject/exception, final-step commit and later-parent-component failure/retry pass; CUDA complete composed force checks also pass memcheck |
| Native Python AM1/RM1/MNDO/PM3 | ✓ | ✓ | Same-instance run/forces/Evaluate/MD/Minimize, input edits/retry and twelve independent external E/q/ΔHf/full-force fixtures pass on CPU and GH200. All 53 interface checks pass in the CUDA build. Python CUDA exposes VelocityVerlet and steepest descent; the CPU workflow gate uses LBFGS |
| Host edits between MD chunks | ✓ | ✓ | Direct AM1/RM1/MNDO/PM3+VelocityVerlet continuation passes coordinate/velocity and count/type edits, plus failed-refresh retry. CPU box refresh and CUDA unsupported-box rejection/restore pass. MPI change/error propagation passes two-rank units. The same-owner Python checks pass on both backends |
| FD Hessian via `vib::Hessian` | ✓ | ○ | Existing CPU AM1 workflow; new MNDO/PM3 and CUDA Hessian workflows have no separate acceptance |
| Heat of formation (MOPAC-style) | ✓ | ✓ | OpenMOPAC pins for all four methods. CUDA supports neutral closed-shell CHNO and standalone FP64 AM1 open-shell CHNO molecules up to 32 AOs. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1) |
| NDDO UHF | ✓ | ◐ | CPU and CUDA standalone AM1 run and analytic forces for CH₃, NH₂ and 13-atom aminoalkoxy doublets and CH₂ triplet against OpenMOPAC 23.2.5 energy, heat, populations, charges and all force components (`semiempirical/am1/python_uhf.py`). CUDA requires neutral CHNO in FP64 with at most 32 AOs. The open-shell replay separately checks empty β occupations for H and triplet H₂, warm reuse and recovery after a failed solve. The 14-atom aminoperoxy doublet checks the 32-AO boundary and recovery of both spin densities within two iterations after a failed displaced trial. Mounted UHF is open. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1) Update since that record. The mounted gap is now closed on CPU for AM1 in Evaluate, velocity Verlet MD and steepest descent. OpenMOPAC 23.2.5 pins cover CH₃, NH₂ and CH₂. Accepted steps retain both spin densities through failed or rejected trials. CUDA remains standalone. [evidence](../../tests/cpu/semiempirical/test_am1.cpp) |
| NDDO COSMO / Γ-PBC | ○ | ○ | Molecular AM1 under wrap unwraps an isolated fragment |
| CPU NDDO SCF acceleration and input guard | ✓ | ○ | Pulay DIIS (six vectors, residual FP−PF), two-center blocks cached once per geometry (OpenMP build, 2 GiB budget), BLAS-3 pseudo-diagonalization once the commutator is below 0.05 eV, BLAS `dsyrk` density, OpenMP Fock and force pair loops; compensated energy sum. Atom pairs closer than 0.6 × the covalent-radius sum are refused before the SCF. 205-atom PBIX-Br trimer and 674-atom chain vs AmberTools SQM: [`benchmarks/compare/am1-sqm`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/am1-sqm/README.md); CUDA NDDO keeps its own loop and has no contact guard |
| AM1 UHF spin populations and spin squared | ✓ | ○ | Standalone AM1 reports valence electron counts, atomic spin populations and the expectation of S². Fixed-density tests use the original [OpenMOPAC 23.2.5 AUX files](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/uhf-23.2.5/outputs) for CH₃, NH₂ and CH₂. The archived NH₂ density has a maximum absolute Fock commutator element of 4.26e-7 eV. Only the converged nitrogen spin comparison uses 1.0786087626597032 e from an independent AM1 iteration with the AUX overlap and initial spin densities. Equal mixing of input and output densities continued until every unmixed difference in both spin channels was below 1e-14 e. The population tolerance remains 1e-7 e per atom. [evidence](../../tests/cpu/semiempirical/internal/test_nddo_spin.cpp) |
| NDDO orbital energies, occupations and HOMO-LUMO gaps | ✓ | ✓ | Restricted AM1, RM1, MNDO and PM3. Standalone open-shell AM1 reports separate alpha and beta spectra. Mounted UHF remains open. [OpenMOPAC comparison](https://github.com/MolCrafts/Atomiverse/blob/e88e6b6aa7e88aaa0683c4e18a7b6654d161aefd/tests/cpu/semiempirical/internal/test_nddo_solver.cpp "Local [evidence](../../tests/cpu/semiempirical/internal/test_nddo_solver.cpp)") Update since that comparison. Mounted CPU AM1 now reports both spin channels through `last_result()`. [evidence](../../python/tests/semiempirical/test_nddo_orbitals.py) [evidence](../../tests/cuda/semiempirical/test_nddo_orbitals.cu) |

## 2. DFTB

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| DFTB0 | ✓ | ✓ | Non-SCC energy, Mulliken charges and analytic forces (HF + Pulay + repulsive). CPU and CUDA C++ match DFTB+ 26.1 on H₂, water, CO and a 128-atom urea cluster with mio-1-1. FP64 parity includes the weak forces in six aligned waters. CPU Python verifies all three outputs from one forces(frame) call on the same five decks. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb0) CPU clusters also support 3ob-3-1, checked against DFTB+ 26.1 for formamide and a distorted dimer. [evidence](../../python/tests/test_dftb0_3ob.py) C++ checks cover both atom orders and the frontier levels. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| DFTB0 charge | ✓ | ○ | Signed molecular charge for closed shells. DFTB+ 26.1 pins cover ammonium and acetate energies with mio-1-1 and 3ob-3-1, plus gross charges and signed forces with mio-1-1. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| DFTB3 charge | ✓ | ○ | Closed-shell molecular 3ob-3-1 with signed integer charge. DFTB+ 26.1 pins cover ammonium and acetate energies, gross charges and signed forces with full third order and DampXH exponent 4. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| DFTB2 CM5 charges | ✓ | ○ | DFTB+ 26.1 CM5 charges for water, formamide and ammonium with mio-1-1 and 3ob-3-1. Molecular charges agree within 1e-5 e per atom and sum to the input charge within 1e-9 e. [evidence](../../tests/cpu/semiempirical/test_dftb2_cm5.cpp) |
| DFTB2 (SCC) | ✓ | ○ | mio-1-1 + 3ob-3-1 (H/C/N/O); `lattice` γ is Ewald Closed-shell 3ob clusters accept signed charge. DFTB+ 26.1 pins cover NH₄⁺ and HCOO⁻ at 0 and 20000 K, including free and internal energies, occupations, gross charges and forces. [evidence](../../python/tests/test_dftb2_3ob_charge.py) |
| DFTB3 | ✓ | ○ | Neutral closed-shell CHNO molecules with 3ob-3-1. DFTB+ 26.1 pins cover energy, gross charges and signed nuclear forces. Periodic MioSketch remains an undamped mixed set. No spin, stress, k mesh or dispersion. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb3) The earlier k-mesh exclusion and gap now apply only to MioSketch. See Multi-k periodic DFTB3 for periodic 3ob. [evidence](../../python/tests/test_dftb3_kmesh.py) Native energy, charge and force pins [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| DFTB3 γ^h (DampXH) | ✓ | ○ | Molecular 3ob exponent 4 on X–H and H–H, including both directed Hubbard derivatives and their force contributions. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb3) 3ob clusters and Γ lattices accept a positive X–H and H–H exponent (default 4) or no damping. Full third order retains both directed derivatives. DFTB+ 26.1 energy, charge and force pins cover 4, 3.5 and off. [evidence](../../python/tests/test_dftb3.py) |
| DFTB2 fixed-density band path | ✓ | ○ | Periodic mio and 3ob eigenvalues in Frame units after calc_energy. DFTB+ 26.1 pins cover every CO band at Gamma and off the integration mesh. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp) |
| DFTB3 Ewald γ | ✓ | ○ | Neutral closed-shell 3ob-3-1 at Γ with DampXH and periodic SK images. DFTB+ 26.1 pins cover energy, gross charges and signed forces. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb3) |
| DFTB3 live evaluators | ✓ | ○ | 3ob-3-1 with MD, fixed-cell relaxation, NEB, MC and finite-difference Hessians. DFTB+ 26.1 pins cover displaced water. [evidence](../../python/tests/test_dftb3.py) |
| DFTB3 result invalidation | ✓ | ○ | Changing the Hamiltonian or k points clears all last results together. Rejected settings preserve them. Recalculation agrees with a fresh method within 1e-10 eV and 1e-10 e. [evidence](../../tests/cpu/semiempirical/test_dftb3_3ob_settings.cpp) |
| DFTB3 diagonal third order | ✓ | ○ | On-site cubic SCC with explicit Hubbard derivatives for 3ob. DFTB+ 26.1 pins cover total and cubic energies, gross charges and signed forces of an asymmetric water dimer in isolation and at periodic Gamma. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| DFTB3 diagonal third-order stress | ✓ | ○ | All nine stress entries for sheared 3ob water agree within 1e-5 eV/Å³ with strained DFTB+ 26.1 energies at Gamma and on a shifted 2 × 2 × 2 mesh, including translated self-images. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_stress.cpp) |
| Collinear spin-DFTB2 | ✓ | ○ | MioSketch HOAO (`ShellResolvedSpin = No`); ThreeOb is closed-shell |
| Molecular 3ob spin-DFTB2 | ✓ | ○ | The closed-shell restriction above now applies to 3ob lattices only. Molecular PBE spin constants at 0 K use either the outer-shell diagonal or the full shell matrices. NO and O2 energies, atomic spins, charges and forces agree with DFTB+ 26.1. [evidence](../../tests/cpu/semiempirical/test_dftb2_3ob.cpp) |
| Molecular closed-shell DFTB2 | ✓ | ✓ | Molecular SCC at 0 K with mio-1-1 and 3ob-3-1. Neutral and protonated formamide energies, gross charges and signed analytic forces against DFTB+ 26.1. [evidence](../../tests/cuda/semiempirical/test_dftb2.cu) |
| Molecular 3ob spin-DFTB3 | ✓ | ○ | Molecular 3ob spin at 0 K supersedes the spin exclusion above. Atomic and shell-resolved PBE constants, full third order and DampXH. NH2 doublet and CH2 triplet energies, cubic terms, charges, spins and forces agree with DFTB+ 26.1. [evidence](../../tests/cpu/semiempirical/test_dftb3.cpp) |
| Molecular orbital DFTB+U | ✓ | ○ | Restricted mio clusters at 0 K. Self-consistent FLL on s, p or joint sp blocks. DFTB+ 26.1 checks cover energies, populations, charges, forces and molecular virials. [evidence](../../tests/cpu/semiempirical/test_dftb2_hubbard.cpp) |
| Fermi filling with molecular orbital DFTB+U | ✓ | ○ | Restricted mio clusters above 0 K. DFTB+ 26.1 checks on NH3 cover s, p and joint sp FLL energies, populations, occupations, entropy, Mermin energy and signed forces. The s references use H with atomic SCC and N with shell SCC because N s alone gives order-dependent atomic SCC in the reference. [evidence](../../tests/cpu/semiempirical/test_dftb2_hubbard.cpp) |
| Molecular DFTB2 D4 | ✓ | ○ | EEQ2019 charges, BJ damping and optional ATM for isolated mio and 3ob clusters. DFTB+ 26.1 dispersion energy and signed force increments for a neutral water dimer and hydrated hydroxide. [evidence](../../tests/cpu/semiempirical/test_dftb2_dispersion.cpp) |
| Molecular LC-DFTB | ✓ | ○ | Restricted OB2 base clusters at 0 K. Energy, exchange, Mulliken charges and frontier gaps agree with DFTB+ 26.1 on amino-cyano polyenes and separated ammonia and formaldehyde. Energy only. [evidence](../../tests/cpu/semiempirical/test_dftb2_lc.cpp) |
| Molecular LC-DFTB forces | ✓ | ○ | Analytic forces supersede the energy-only restriction above. DFTB+ 26.1 signed forces on ammonia and formaldehyde at 3 and 9 Angstrom, including overlap and screened exchange derivatives. [evidence](../../tests/cpu/semiempirical/test_dftb2_lc.cpp) |
| Shell-resolved collinear spin | ✓ | ○ | Molecular mio DFTB2 with full W matrices, atomic spin and analytic forces against DFTB+ 26.1 (O₂ and NO) [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) |
| Molecular shell-resolved SCC | ✓ | ○ | DFTB2 mio-1-1 shell populations, atomic charges, energy and analytic forces on formamide. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |
| DFTB+U | ✓ | ○ | Equal-filling energy; forces are finite differences of the total energy with a new SCC run at each displacement. No per-shell \(U_\ell\), stress or k mesh in the original implementation. Ground-state mio at 0 K now supports folded and full meshes. The correction uses the weighted populations before squaring. Energies, gross charges and force differences agree with DFTB+ 26.1 plus the equal-filling term. Stress and shell-dependent U remain unavailable. [evidence](../../tests/cpu/semiempirical/test_dftb2_hubbard.cpp) [evidence](../../tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp) |
| D3 dispersion (mol + Γ-PBC) | ✓ | ○ | DFTB2 BJ with optional ATM, orthorhombic PBC, no D4 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) Also supports triclinic PBC. [evidence](../../python/tests/test_dftb2.py) |
| DFTB3 D3(BJ) dispersion | ✓ | ○ | For 3ob clusters and lattices, including the optional Axilrod-Teller-Muto term. This supersedes the earlier 3ob dispersion exclusion. DFTB+ 26.1 energy and force increments at fixed SCC charges for a uracil stack and an orthorhombic crystal, with and without ATM. [evidence](../../tests/cpu/semiempirical/test_dftb3_dispersion.cpp) At Gamma, all six stress increments including shear match DFTB+ 26.1 for the crystal and skew H2, with and without ATM. |
| DFTB-D3 three-body (ATM) | ✓ | ○ | DFTB2 option, molecular and orthorhombic energy, forces and strain against DFTB+ and simple-dftd3 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) Also verified for triclinic cells with repeated atom images. [evidence](../../python/tests/test_dftb2.py) |
| DFTB-D3 triclinic cell | ✓ | ○ | The periodic D3 sum of DFTB2 throws unless the box is orthorhombic (former restriction, now removed). BJ and ATM energies, charges, forces and stress agree with DFTB+ 26.1 in skew cells. [evidence](../../python/tests/test_dftb2.py) |
| SK beyond H/C/N/O | ✓ | ○ | mio-1-1 ships P and S; in-tree tables are H/C/N/O and throw for lattices and shell SCC. Molecular mio-1-1 DFTB2 with atomic SCC now includes P and S with s/p/d orbitals. DFTB+ 26.1 pins cover energy, charges, signed forces and cluster virial including mixed CHNO contacts. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |
| On-site correction | ✓ | ○ | DFTB+ `OnSiteCorrection` Restricted mio-1-1 clusters at 0 K and with Fermi filling. Energies, occupations, entropy, charges and analytic forces against DFTB+ 26.1 [evidence](../../python/tests/test_dftb2_onsite.py) |
| Spin-polarized molecular DFTB2 on-site correction | ✓ | ○ | Collinear mio-1-1 clusters at 0 K with atomic SCC and explicit spin and on-site parameters. This resolves the molecular spin gap below at 0 K. DFTB+ 26.1 checks of doublet NO and triplet O2 cover total and correction energies, charges, spin populations and signed forces. [evidence](../../tests/cpu/semiempirical/test_dftb2_onsite.cpp) |
| DFTB2 on-site correction at Gamma | ✓ | ○ | Neutral restricted mio-1-1 lattices at 0 K. DFTB+ 26.1 energy increment, charges, forces and tensor stress in a skew water cell before and after a lattice translation. [evidence](../../tests/cpu/semiempirical/test_dftb2_onsite_gamma.cpp) |
| Γ-point periodic DFTB2 | ✓ | ○ | Ewald γ energy pinned vs DFTB+; analytic F/σ on MioSketch (periodic σ unit-gated); ThreeOb is molecular only (DFTB+ 26.1 polar water pins for forces and all nine stress entries use mio-1-1). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) Update superseding the molecular restriction above. ThreeOb now covers neutral closed-shell Γ cells at 0 K. DFTB+ 26.1 pins cover energy, gross charges, signed forces and nine stress entries for 6- and 12-atom skew formamide cells. [evidence](../../python/tests/test_dftb2_3ob_lattice.py) Restricted mio at 3000 K on distorted graphite, Mermin and internal energies, occupations, charges, forces and stress against DFTB+ 26.1. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp) Neutral closed-shell 3ob-3-1 at Γ matches DFTB+ 26.1 at 3000 K and 20000 K for occupations, entropy, internal and free energies, charges, forces and stress in CO and skew formamide. |
| DFTB0 periodic | ✓ | ○ | Neutral insulating mio-1-1 cells at Γ and on Monkhorst–Pack meshes. DFTB+ 26.1 pins cover energies, bands, Mulliken charges, forces and tensor stress. [evidence](../../python/tests/test_dftb0_periodic.py) Neutral 3ob-3-1 cells at 0 K. DFTB+ 26.1 pins cover energy, every band, charges, forces and all nine stress entries for CO, skew formamide and distorted diamond at Γ and on folded and full 3×1×1 meshes. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| Multi-k periodic DFTB2 | ✓ | ○ | DFTB+ 26.1 polar mio-1-1 cell, folded and full 3×1×1 meshes, energy, forces and tensor stress; displaced 512-carbon diamond on a folded 2×2×2 mesh. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) Fixed-charge mio Fermi filling at 3000 K on distorted graphite, folded and full 3×1×1 and 2×2×2 meshes against DFTB+ 26.1. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp) Neutral closed-shell 3ob-3-1 at 0 K. Full and folded 3×1×1 meshes match DFTB+ 26.1 for energy, gross charges, signed forces and all stress components in skew formamide. Full and folded 3×1×1 3ob-3-1 meshes share one Fermi level at 3000 K and 20000 K. DFTB+ 26.1 pins cover CO and skew formamide occupations, entropy, internal and free energies, charges, forces and stress. |
| Multi-k periodic DFTB3 | ✓ | ○ | Neutral closed-shell 3ob-3-1 at 0 K. Full and folded meshes and explicit unequal weights reproduce DFTB+ 26.1 energies, gross charges and signed forces for skew water and distorted diamond. [evidence](../../python/tests/test_dftb3_kmesh.py) Native energy, charge and force pins [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| DFTB2 analytic gradient / stress | ✓ | ○ | Molecular, Γ and multi-k variants, with the pins of the rows above. No stress with +U |
| DFTB+U Γ-point cell stress | ✓ | ○ | Supersedes the stress exclusions in DFTB+U and DFTB2 analytic gradient / stress for mio lattices at Γ. Equal-filling charge response, including shear. Full tensor checked against DFTB+ 26.1 strained energies and Mulliken charges with and without the equal-filling term. [evidence](../../tests/cpu/semiempirical/test_dftb2_hubbard.cpp) |
| DFTB3 k-point stress | ✓ | ○ | Periodic 3ob stress at fixed fractional k points. Full and time-reversal folded shifted meshes include self-images and the energy-weighted density. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| DFTB+U k-mesh stress | ✓ | ○ | Supersedes the +U stress exclusions above for mio lattices at 0 K. Atomic equal filling uses weighted populations at fixed fractional k points. Full and folded meshes match the DFTB+ 26.1 tensor plus the strain derivative of the equal-filling energy. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc_kmesh.cpp) |
| DFTB3 3ob phosphorus and sulfur | ✓ | ○ | 3ob-3-1 with P and S d orbitals and full third order. DFTB+ 26.1 pins cover total and cubic energy, gross charges and forces for phosphine, dimethyl sulfide and phosphorothioate under rotation, plus phosphorothioate stress at Gamma and on a shifted mesh. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_elements.cpp) |
| DFTB3 Gamma stress | ✓ | ○ | ThreeOb periodic cell at Gamma with DampXH and full third order. This supersedes the stress exclusion above for that case. DFTB+ 26.1 pins cover all nine entries in sheared polar cells. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density.cpp) |
| TD-DFTB | ✓ | ○ | Closed-shell Γ mio excitation energies via DFTB2.td_casida. DFTB+ 26.1 H₄ and H₂O singlets and triplets within 1e-4 eV. Gradients and open-shell references remain open. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/td-dftb) Beyond Γ, CPU mio singlets and triplets on insulating C₂ and C₄ meshes agree within 1e-4 eV with weighted Niehaus response from DFTB+ 26.1 orbitals and charge probes. Mesh optics remain open. [evidence](../../python/tests/test_td_dftb2_kmesh.py) DFTB3.td_casida covers neutral closed-shell 3ob cluster singlets. Water and formaldehyde match the projected full charge response of DFTB+ 26.1 orbitals and frozen shifts within 1e-4 eV. [evidence](../../python/tests/test_td_dftb3.py) Periodic, triplet and open-shell 3ob response remain open. Molecular 3ob triplets now supersede the triplet exclusion above and in Gaps. Neutral closed-shell water and formaldehyde match DFTB+ 26.1 Casida with frozen third-order shifts within 1e-4 eV. Electric dipole strengths vanish. [evidence](../../tests/cpu/semiempirical/test_td_dftb3.cpp) |
| LC-DFTB / Fermi filling / GBSA | ○ | ○ | LC-DFTB and GBSA are open. Restricted molecular Fermi filling has its own row. |
| DFTB3 Fermi filling of molecular ions | ✓ | ○ | Restricted 3ob-3-1 clusters with signed charge and electronic temperature. DFTB+ 26.1 occupations, gross charges, entropy, internal and Mermin energies and analytic forces for ammonium, acetate and stretched H3+. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_ions.cpp) |
| DFTB2 molecular Fermi filling | ✓ | ○ | Restricted Γ clusters, mio and 3ob. DFTB+ 26.1 occupations, charges, entropy, internal and Mermin energies and analytic forces. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) Molecular mio also supports collinear spin with fixed alpha and beta counts. NO doublet and CH2 triplet at 5000 and 20000 K match DFTB+ 26.1 occupations, charges, spins, Mermin energy and signed forces. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |
| DFTB2 3ob spin-constrained Fermi filling | ✓ | ○ | Molecular 3ob-3-1 with atomic or shell spin constants conserves each spin count to 1e-9 e. NO and O2 at 5000 and 20000 K match DFTB+ 26.1 free and internal energies, entropy, occupations, charges, spins and signed forces. [evidence](../../tests/cpu/semiempirical/test_dftb2_3ob.cpp) |
| Fixed-spin molecular DFTB3 Fermi filling | ✓ | ○ | Molecular 3ob with independent alpha and beta counts. DFTB+ 26.1 pins for the NH2 doublet and CH2 triplet at 10000 K cover atomic and shell-resolved PBE constants, occupations, charge and spin populations, entropy, internal and Mermin energies and free-energy forces. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_filling.cpp) |
| DFTB2 molecular GBSA | ✓ | ○ | Still kernel with OBC-II radii, exact or smoothed accessible area. DFTB+ 26.1 mio water and ammonium energies, charges and analytic forces. Isolated ion and intersecting spheres checked analytically. [evidence](../../tests/cpu/semiempirical/test_dftb2_gbsa.cpp) This supersedes the GBSA gap in the combined LC-DFTB row above. |
| DFTB2 molecular gross-charge derivatives | ✓ | ○ | Closed-shell molecular atomic SCC at 0 K. Signed Mulliken derivatives for selected or all atoms agree with DFTB+ 26.1 on water and formamide for mio-1-1 and 3ob-3-1 within 1e-5 e/Å. [evidence](../../tests/cpu/semiempirical/test_dftb2_charge_derivatives.cpp) |
| DFTB3 molecular orbitals | ✓ | ○ | Restricted 3ob levels, occupations and HOMO-LUMO gap at zero and finite electronic temperature. DFTB+ 26.1 results.tag for water, hydroxide and stretched H2 at 300 K. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_filling.cpp) |
| DFTB2 molecular neighbor coverage | ✓ | ○ | Full molecular lists for mio and 3ob cluster assembly, charge interactions and analytic forces. DFTB+ 26.1 formamide, NO and O2 pins. Evaluate rejects missing partners and counts each owner once across cell faces. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |
| DFTB2 molecular point charges | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_dftb2_point_charges.cpp) |
| DFTB3 molecular Fermi filling | ✓ | ○ | Restricted molecular 3ob-3-1 with DampXH and full third order. DFTB+ 26.1 pins cover occupations, charges, TS, internal and Mermin energies and forces at 0 K, 300 K and 10000 K. [evidence](../../tests/cpu/semiempirical/test_dftb3.cpp) |
| DFTB2 molecular SKF import | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_slater_koster_set.cpp) |
| DFTB0 molecular Fermi filling | ✓ | ○ | Molecular mio-1-1 and 3ob-3-1 at fixed electron count. Occupations, entropy, internal and Mermin free energies, Mulliken charges and analytic forces. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| DFTB0 periodic Fermi filling | ✓ | ○ | Neutral mio-1-1 cells with one chemical potential at positive temperature. DFTB+ 26.1 occupations, entropy, internal and free energies, charges, forces and stress at Γ and on folded, full and shifted meshes. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| DFTB0 3ob periodic Fermi filling | ✓ | ○ | Neutral 3ob-3-1 cells share one chemical potential across the mesh. DFTB+ 26.1 pins cover occupations, entropy, internal and Mermin energies, charges, forces and stress at Γ and on folded, full and shifted meshes. [evidence](../../tests/cpu/semiempirical/test_dftb0.cpp) |
| DFTB3 periodic Fermi filling | ✓ | ○ | Neutral 3ob-3-1 cells at Gamma and on full, folded and explicitly weighted meshes. DFTB+ 26.1 pins cover occupations, entropy, internal and Mermin energies, charges, forces and stress in skew water, diamond and hydrogen chains. [evidence](../../tests/cpu/semiempirical/internal/test_dftb3_density_periodic_fermi.cpp) |
| DFTB0 Python device selection | ✓ | ✓ | For neutral closed-shell mio-1-1 molecules at 0 K, one `calc_forces(frame)` call publishes energy, Mulliken charges and signed forces. Both devices match DFTB+ 26.1 on H₂ at two distances, water, CO and 16 urea molecules. [evidence](../../tests/cuda/semiempirical/test_dftb0.cu) |
| DFTB2 molecular electric field | ✓ | ○ | Static field during SCC with mio-1-1 and 3ob-3-1. Energy shifts, Mulliken charges and forces against DFTB+ 26.1. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |
| DFTB2 molecular electrostatic potential | ✓ | ○ | Electron sign, Cartesian points in Å and results in Hartree/e. Water and ammonium against DFTB+ 26.1 at 1e-6 Hartree/e absolute. [evidence](../../tests/cpu/semiempirical/test_dftb2_potential.cpp) |
| DFTB2 valence electron count | ✓ | ○ | At 0 K, mio and 3ob report both spins even when orbital occupations are empty. DFTB+ 26.1 reference charges cover NO, O2, H2+ and a periodic H2 cell on full and folded meshes. [evidence](../../tests/cpu/semiempirical/test_dftb2.cpp) |
| DFTB3 valence electron count | ✓ | ○ | The accepted density includes both spins and normalized k-point weights. DFTB+ 26.1 gross charges cover NH2, CH2, periodic water and diamond. [evidence](../../tests/cpu/semiempirical/test_dftb3.cpp) |
| DFTB2 atom-resolved external potential | ✓ | ○ | Molecular SCC with sampled electron energies and Cartesian gradients. Energies, charges and forces against DFTB+ 26.1 on mio-1-1 and 3ob-3-1. [evidence](../../tests/cpu/semiempirical/test_dftb2_scc.cpp) |

## 3. Extended tight binding (xTB)

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| GFN0 | ✓ | ✓ | Isolated closed-shell H/C/N/O with integer occupations. FP64 Evaluate publishes energy and EEQ charges with or without analytic forces. The FD Hessian is checked on CPU only. CPU Python Evaluate replays five xTB 6.8.0 cases. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn0-xtb) CPU also covers P and S with 3s, 3p and real 3d shells. Energies, EEQ charges and analytic forces checked against xtb 6.8.0 at 0 K for H₃PS with formamide, P₂H₄, H₂S₂ and the H₃PS⁺ doublet. [evidence](../../python/tests/semiempirical/test_gfn0.py) [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) CPU also covers F and Cl. At 0 K, energies, EEQ charges and signed forces agree with xTB 6.8.0 for HF, CH₃Cl, CH₂FCl and the CH₂FCl⁺ doublet. [record](https://github.com/MolCrafts/Atomiverse/blob/5b88b3692cf60a34eadef7ff4b45d115e2bbe5e3/tests/cpu/semiempirical/test_gfn0.cpp) Python Evaluate on CUDA publishes energy, Hamiltonian EEQ charges and analytic forces. Five molecular cases match xtb 6.8.0 and FP64 CPU results. [evidence](../../tests/cuda/semiempirical/test_gfn0.cu) |
| GFN1 | ✓ | ◐ | Closed-shell H/C/N/O free energies, analytic forces, occupations and charges compared through CPU and CUDA Evaluate with xtb 6.8.0 at 0, 300, 10000 and 20000 K. CUDA Evaluate uses a resident SCC graph with dense matrices. FP64 energy and each force component agree to 1e-9 relative on all 16 cases, including exact symmetry zeros. CPU coverage also includes integer occupations and a water FD Hessian comparison against xtb 6.7.1. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn1-xtb) CPU also covers P and S (3s, 3p, 3d). Energies, charges, occupations and analytic forces agree with xtb 6.8.0 for H₃PS with formamide, P₂H₄ and H₂S₂ at 300 K. [evidence](../../python/tests/semiempirical/test_gfn1_elements.py) CPU vacuum clusters also support F and Cl. Free energies, analytic forces, charges, occupations and all spatial levels agree with xtb 6.8.0 for HF, CH₃Cl and CH₂FCl at 300 K. [evidence](../../python/tests/data/gfn1_f_cl.jsonl) |
| GFN1 ALPB | ✓ | ○ | Molecular solution free energies and forces at equal gas and solution volumes. The reaction field uses CM5 charges in the shell SCC loop. [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) |
| GFN2 ALPB | ✓ | ○ | Molecular SCC, solvent free energy and analytic forces at equal gas and solution volumes. The reaction field uses Mulliken charges. [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN1 integer open shells | ✓ | ✓ | H/C/N/O doublets and triplets. Shared orbitals through 0.1 K; above it both spin populations are conserved with separate Fermi levels. [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) On CUDA doublet CH3 and triplet O2 free energies, entropy, occupations, charges and forces agree with xtb 6.8.0 and CPU FP64 at 0, 300 and 10000 K. Newton steps conserve each spin count, and every convergence check uses a full diagonalization. [evidence](../../tests/cuda/semiempirical/test_gfn1_spin.cu) |
| GFN1 Wiberg bond orders | ✓ | ✓ | Full symmetric matrix from converged total and spin densities. Benzene and thermal water checked against tblite 0.8.0, triplet oxygen against xtb 6.8.0. [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) CUDA agrees with tblite 0.8.0 within 1e-5 for benzene at 300 K and water at 10000 K, and with CPU FP64 within 1e-9 relative or 1e-10 absolute, including open shells. [evidence](../../tests/cuda/semiempirical/test_gfn1_bond_orders.cu) |
| GFN2 static electric field | ✓ | ○ | [evidence](../../python/tests/semiempirical/test_gfn2_electric_field.py) |
| GFN1 static electric field | ✓ | ✓ | [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) [evidence](../../tests/cuda/semiempirical/test_gfn1.cu) |
| GFN2 molecular Fermi filling | ✓ | ○ | Molecular singlets with shared spatial orbitals. Occupations, entropy, free energy, charges and analytic forces compared with xtb 6.8.0 on a narrow-gap hydrogen chain at 0, 300 and 10000 K. [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN1 molecular bromine and iodine | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) |
| GFN2 molecular bromine and iodine | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2_basis.cpp) |
| GFN2 periodic Fermi filling | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2_thermal.cpp) |
| GFN1 molecular boron and silicon | ✓ | ○ | Vacuum clusters with B (2s, 2p) and Si (3s, 3p, 3d). Total energies, Mulliken charges and signed forces agree with xtb 6.8.0 for distorted BH3 and SiH4 at 300 K. Energies also checked for phosphine borane and silylamine. [evidence](../../tests/cpu/semiempirical/test_gfn1_geometry.cpp) |
| GFN2 molecular pairs | ✓ | ○ | A full neighbor list supplies distinct molecular partners for the energy and analytic forces, including wrapped molecules. [evidence](../../integration/gfn2.cpp) [evidence](../../tests/cpu/semiempirical/test_gfn2_thermal.cpp) |
| GFN1 and IPEA molecular neighbors | ✓ | ✓ | Full molecular rows for shell couplings, dispersion, analytic forces and vertical ion energies. [evidence](../../tests/cpu/semiempirical/test_xtb_system.cpp) CUDA reads the registered list and raises an error for a pair beyond its cutoff. [evidence](../../tests/cuda/semiempirical/test_gfn1.cu) |
| GFN0 molecular neighbors for EEQ and shell pairs | ✓ | ○ | The full neighbor list covers every molecular partner for EEQ, shell assembly and their analytic derivatives. Energies, charges and signed forces on distorted water and formamide are checked against xtb 6.8.0. [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) |
| GFN2 spin-constrained Fermi filling | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN2 spin-polarized Fermi filling | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2_spin_polarization.cpp) |
| GFN1 orbital spectrum | ✓ | ✓ | Spatial levels and integer-alpha frontier gaps in eV checked against xtb 6.8.0 for water and doublet CH3 at 300 and 10000 K. [evidence](../../python/tests/semiempirical/test_gfn1.py) CUDA water levels and gaps after energy and force calls agree with xtb 6.8.0 at 300 and 10000 K and with CPU FP64. [evidence](../../tests/cuda/semiempirical/test_gfn1_orbitals.cu) |
| GFN0 orbital spectrum | ✓ | ○ | Spatial levels and gaps at the integer alpha electron count agree with xtb 6.8.0 within 0.0001 eV for water at 0 K, distorted cyclobutadiene at 1200 K and 4000 K and its doublet cation at 4000 K. [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) |
| GFN2 orbital spectrum | ✓ | ○ | Spatial levels, occupations and integer-alpha gaps against xtb 6.8.0 for neutral water at 10000 K and its doublet cation at 0 K. [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN2 spin-resolved orbital spectra | ✓ | ○ | Alpha and beta levels, occupations and frontier gaps for collinear spin polarization. [evidence](../../tests/cpu/semiempirical/test_gfn2_spin_polarization.cpp) |
| GFN0 fractional occupations | ✓ | ○ | Restricted Fermi filling at fixed spin populations. Occupations, entropy, Helmholtz free energy, EEQ charges and analytic forces for distorted cyclobutadiene at 1200 K and 4000 K against xtb 6.8.0. [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) |
| GFN0 boron and silicon | ✓ | ○ | Molecular BH3, SiH4 and BF3 energies, EEQ charges, occupations and signed forces against xTB 6.8.0 at 0 K in both atom orders. [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) |
| GFN2 periodic stress | ✓ | ○ | Neutral closed-shell H/C/N/O/F at Γ. Triclinic energy, charges, forces and all stress entries against tblite 0.8.0 on 6 and 12 atoms. [evidence](../../python/tests/test_gfn2_stress.py) |
| GFN1 periodic stress | ✓ | ○ | Neutral cells at Gamma including D3(BJ). All nine stress entries agree with tblite 0.8.0 for a triclinic water crystal and its doubled cell. [evidence](../../tests/cpu/semiempirical/test_gfn1_lattice.cpp) |
| GFN2 Wiberg bond orders | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN1 periodic | ✓ | ○ | Neutral cells at Γ. Energy, charges and analytic forces agree with tblite 0.8.0 for a skew water crystal, a wrapped image and a doubled cell. [evidence](../../tests/cpu/semiempirical/test_gfn1_lattice.cpp) |
| GFN2 periodic energy and forces | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN0 bromine and iodine | ✓ | ○ | Molecular CH₃Br and CH₃I at 300 K. Free energies, Hamiltonian EEQ charges and signed forces checked against xtb 6.8.0, including Br to I substitution with 19 orbitals. [evidence](../../tests/cpu/semiempirical/test_gfn0.cpp) |
| GFN2 spin polarization | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) [evidence](../../integration/gfn2.cpp) |
| GFN2 CPCM-X in water | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN0 integer open shells | ✓ | ○ | Restricted integer occupations at 0 K. Doublet CH3 and triplet CH2 energies, EEQ charges and analytic forces checked against xTB 6.8.0. [evidence](../../python/tests/semiempirical/test_gfn0.py) |
| GFN2 | ✓ | ○ | H/C/N/O/F/P/S. Python single_point passes four xtb 6.8.0 energy and full-vector checks. Water FD Hessian checked against xtb 6.7.1. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb) Two additional xtb 6.8.0 checks cover energies, charges and signed forces for Gly24 and Gly53 aldehydes. tblite 0.8.0 energy, charge and signed force checks for F run from hydrogen fluoride through fluorinated Gly53. CPU also covers P and S (3s, 3p, 3d). Energies, Mulliken charges and signed forces agree with xtb 6.8.0 for PH₃, H₂S, H₃PS, P₂H₄, H₂S₂ and FP(=S)(NH₂)OCH₃ at 0 K. [evidence](../../python/tests/semiempirical/test_gfn2.py) [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) Restricted integer occupations at 0 K. Python energy, charges and signed forces for doublet methyl and triplet oxygen agree with xtb 6.8.0. [evidence](../../python/tests/test_gfn2_open_shell.py) Molecular coordination and its force response use the same full list of distinct neighbors. [evidence](../../integration/gfn2.cpp) [evidence](../../tests/cpu/semiempirical/test_gfn2_pairs.cpp) Molecular B and Cl at 0 K. Energies, Mulliken charges and signed forces for BH₃, CH₃Cl and BF₂Cl agree with xtb 6.8.0. |
| GFN2 GBSA | ✓ | ○ | Molecular energies, Mulliken charges and forces in the equal-volume standard state. [evidence](../../tests/cpu/semiempirical/test_gfn2_gbsa.cpp) |
| GFN1 GBSA | ✓ | ○ | Molecular SCC with CM5 charges, the Still kernel and a solvent-accessible surface. Polar and surface terms, total energy, Mulliken charges and forces checked against xtb 6.8.0 for formamide and hydronium. [evidence](../../tests/cpu/semiempirical/test_gfn1_gbsa.cpp) |
| GFN2 AES (quadrupole) + self-consistent D4 | ✓ | ○ | Joint AES and D4 SCC gradient. All 45 force components within 0.001 eV/Å of xtb 6.8.0 on water, rotated stretched water and nonplanar formamide. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb) |
| GFN2 molecular dipole and quadrupole | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2.cpp) |
| GFN2 molecular density and overlap matrices | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn2_matrices.cpp) |
| GFN1 molecular dipole | ✓ | ○ | [evidence](../../tests/cpu/semiempirical/test_gfn1.cpp) |
| GFN2 molecular lithium and sodium | ✓ | ○ | Vacuum clusters with shared orbitals. Singlet LiH, NaH, Li(H₂O)⁺ and Na(H₂O)⁺ at 0 K compared with xtb 6.8.0 for total energy, Mulliken charges and signed Cartesian forces. [evidence](../../tests/cpu/semiempirical/test_gfn2_alkali.cpp) |
| IPEA-xTB | ✓ | ◐ | Energy, forces, FD Hessian and ΔSCC VIP/VEA for H/C/N/O/F/P/S/Cl. Polar energies, signed forces, isolated NVE trajectories and the methane Hessian and frequencies through Python vs xtb 6.8.0. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/ipea-xtb) Restricted open shells and independent daughter spins at 300 K. Allyl and methane free energies, charges, forces and gaps vs tblite 0.8.0. [evidence](../../python/tests/semiempirical/test_ipea.py) [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) CUDA covers isolated closed-shell H/C/N/O ground-state energies, charges and signed forces at 300 K. Open shells, vertical gaps and Hessians remain open on CUDA. [evidence](../../tests/cuda/semiempirical/test_ipea.cu) |
| IPEA-xTB phosphorus and sulfur | ✓ | ○ | The 3s, 3p and 3d shells of P and S extend the original H/C/N/O set. Free energy, Mulliken charges and signed forces at 300 K agree with tblite 0.8.0 for (MeO)(HO)P(=S)NH₂. Diphosphane and disulfane also test P–P and S–S bonds. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| IPEA-xTB parent orbital energies, occupations and HOMO-LUMO gap | ✓ | ○ | Parent spatial levels and gap in eV and spin-summed occupations at 300 K, including when ionization and attachment are requested. Water and the OH radical at 300 K vs tblite 0.8.0. The parent spectrum and spin-summed occupations survive both ion solves. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| IPEA-xTB Wiberg bond orders and molecular dipole | ✓ | ○ | Parent observables with both vertical gaps enabled. Water and the allyl radical agree with tblite 0.8.0 at 300 K. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| IPEA-xTB fluorine and chlorine | ✓ | ○ | CH₃F and CH₃Cl at 300 K. Free energies, Mulliken charges and signed forces for the neutral singlet and both doublet ions, plus vertical IP and EA vs xtb 6.8.0. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| GFN1 fluorine and chlorine | ✓ | ✓ | Closed-shell molecules in vacuum. F uses 2s and 2p orbitals and Cl uses 3s, 3p and 3d orbitals. Methyl fluoride and methyl chloride at 300 K are checked against xtb 6.8.0 for free energy, Mulliken charges and analytic forces. [evidence](../../tests/cuda/semiempirical/test_gfn1.cu) |
| IPEA-xTB boron and silicon | ✓ | ○ | Distorted BH₃ and SiH₄ at 300 K. Free energies, Mulliken charges and signed forces for neutral singlets and both doublet ions, plus vertical IP and EA vs tblite 0.8.0. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| IPEA-xTB bromine and iodine | ✓ | ○ | CH₃Br and CH₃I at 300 K. Neutral singlet and doublet ion free energies, charges, signed forces, VIP and VEA vs xtb 6.8.0. Ion calculations preserve the parent. The separate halogen-bond correction is omitted. [evidence](../../tests/cpu/semiempirical/test_ipea.cpp) |
| Periodic / spin / ALPB / GBSA / CPCM-X / Fermi / sTDA-xTB | ◐ | ○ | `--gbsa` is not ALPB. Extra-Z tables too — only isolated neutral closed-shell H/C/N/O singlets are covered for sTDA-xTB. Other variants remain open. [evidence](../../python/tests/test_stda_xtb.py) |
| GFN-FF | ○ | ○ | Classical FF scope-out |

### Evidence and remaining work

| Method / case | Executed evidence | Main remaining gate |
| --- | --- | --- |
| AM1 | `semiempirical/am1` passed, including six AM1/RM1 CHNO energy/q/ΔHf/full-force fixtures; CPU/CUDA transaction and direct MD input boundaries pass, with CPU/CUDA Python composition | Broader-element external forces, larger-system performance and full host-allocator coverage |
| RM1 | `semiempirical/rm1` plus the RM1 fixtures in `semiempirical/am1` passed; CPU/CUDA transaction and direct MD input boundaries pass, with CPU/CUDA Python composition | Remaining parameter coverage, larger-system performance and full host-allocator coverage |
| MNDO | `semiempirical/mndo`: three neutral E/q/ΔHf/full-force pins on CPU and CUDA, plus ammonium and methanoate on CPU. Frame/Evaluate, history/line-search, MD inputs and Python composition pass for neutral molecules | Broader elements/variants and resource/performance qualification beyond the measured clusters |
| PM3 | `semiempirical/pm3`: three neutral E/q/ΔHf/full-force pins on CPU and CUDA, plus ammonium and methanoate on CPU. Frame/Evaluate, history/line-search, MD inputs and Python composition pass for neutral molecules | Broader elements/variants and resource/performance qualification beyond the measured clusters |
| AM1-BCC / ABCG2 | CPU and CUDA match SQM 19 Mulliken and AmberTools 26.0/26.1 corrected charges for phenol and acetate within 6e-4 e per atom (`semiempirical/am1-bcc`) | CUDA covers FP64 closed-shell CHNO with host molpy correction. Full CUDA GAFF parameterization remains open |
| DFTB0 | CPU and CUDA C++ `run`, `forces` and `Evaluate` vs [DFTB+ 26.1](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb0/REFERENCE.md) | CUDA Python binding |
| DFTB2 | `semiempirical/dftb2` passed; concrete SCC Driver and Frame entry points are present | Native CUDA implementation and the variant limits above |
| DFTB3 | Molecular and Γ-periodic 3ob-3-1 with DampXH pass DFTB+ 26.1 energy, charge and force pins in `semiempirical/dftb3` | Spin, stress, k mesh and dispersion |
| GFN0 | CPU and CUDA `Evaluate` passed five xTB 6.8.0 cases including ammonium in `semiempirical/gfn0-xtb/public.cpp`. FP64 energy, charges and signed forces also agree across backends on displaced geometries | Further elements and fractional occupations |
| GFN1 | `semiempirical/gfn1-xtb` passed on CPU and CUDA | CUDA solvation and further elements |
| GFN2 | `semiempirical/gfn2-xtb` passed, including all 45 force components within 0.001 eV/Å of xtb 6.8.0 | CUDA and further element/variant coverage |
| IPEA | `semiempirical/ipea-xtb` passed | CUDA and further element/variant coverage |
| TD-DFTB | `semiempirical/td-dftb` H₄ and H₂O against DFTB+ 26.1 | Excited-state gradients and nonadiabatic couplings |

The DFTB3 MioSketch snapshots combine
mio-style tables with 3ob Hubbard derivatives. They serve only as internal
checks. The external molecular pins use 3ob throughout.

For NDDO, the [executed OpenMOPAC fixture record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/live-23.2.5/README.md)
contains inputs, outputs, versions, hashes, extraction and independent oracle
gradient qualification. CPU and CUDA full forces pass for distorted H₂O,
tilted CO and NH₃ for both methods, together with energy, charge and heat of
formation comparisons. CUDA standalone and mounted Evaluate E/q/F agree;
additive contributions, input changes and failure/retry are covered. The
public force regression also passed memcheck with zero reported errors. Pair
derivative checks passed 31 targeted unit checks and memcheck; 18 two-center
checks passed racecheck. Native SCF and public-force linkage passed with HF/PW/GPW/MD/Minimize
disabled. A separate combined build passed both methods' initial-force
preparation, CUDA MD 2+2 versus four-step continuation and CPU/CUDA four-step
agreement at `dt = 0.01 fs`. Three steepest-descent steps lowered AM1 energy
from `-348.562007416316` to `-348.562025788489 eV` and RM1 energy from
`-345.569010474777` to `-345.569076813789 eV`. This demonstrates short workflow
composition, not converged optimization or NVE energy conservation.
The separate `nddo-nve` sections verify 10 fs energy conservation and
time-step refinement for all four methods; longer-time stability is not established.
CPU/CUDA AM1/RM1 pass actual Armijo acceptance, rejection and exception recovery,
including a later parent component failing after the method succeeds. The
transaction protects accepted electronic guesses; a method's `last_result`
still describes its most recent child evaluation, independently of whether
the complete parent operation subsequently succeeds.

MNDO and PM3 each have their own method case and three
[executed OpenMOPAC fixtures](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/mndo-pm3-23.2.5/README.md).
Both pass E/q/ΔHf/full-force pins, rigid transformations, Frame overwrite versus
mounted accumulation, normal/trial/initial history behavior, failed-parent retry,
short MD continuation with host input edits, and actual native line-search
composition on CPU and CUDA. Their complete method sections pass memcheck;
Python independently checks the same external fixtures and workflow boundaries.
The unique fitted tables feed the existing backend-owned NDDO kernels and
workspace; the new public methods expose physical results and keep solver
indexing/matrices private.

On CPU, MNDO and PM3 also accept closed-shell CHNO ions. The
[charged single points](https://github.com/MolCrafts/Atomiverse/blob/334e2cd883f3d4cee3553c96f538f4dca69cbc7b/python/tests/test_semiempirical.py#L639-L724)
compare NH₄⁺ and HCOO⁻ with AmberTools 26.0 SQM 19. The absolute limits are
0.001 eV each for total energy and heat of formation, 0.0006 e per Mulliken
charge, 1e-8 e for the unrounded sum and 0.002 eV/Å per signed force component.
[Methanoate regressions](https://github.com/MolCrafts/Atomiverse/blob/334e2cd883f3d4cee3553c96f538f4dca69cbc7b/regressions/methods/nddo.py#L18-L20) check the energy
gradient and molecular symmetries. CUDA remains limited to neutral closed-shell
CHNO for these methods. Open shells, heavier elements and long-term stability
of ionic trajectories remain unverified.

The four `nddo-nve` sections pass locally and on GH200 with the same nonzero,
zero-total-momentum initial velocities, O/H masses of 16/1 amu and SCF residual
limits of `1e-10` (density) and `1e-12 eV` (energy). Both time steps integrate
10 fs and sample `E + K` every 0.5 fs. The independently chosen limits are
1 meV per molecule maximum sampled absolute deviation and a fine/coarse ratio
at most 0.4. Initial potential energy remains externally pinned at `1e-6 eV`;
kinetic energy is recomputed from host velocities at every sample.

| Method | CPU maximum deviation at 0.05 fs (eV) | CUDA maximum deviation at 0.05 fs (eV) | Fine/coarse ratio (CPU / CUDA) |
| --- | ---: | ---: | ---: |
| AM1 | 2.53708026e-6 | 2.53708015e-6 | 0.249820 / 0.249820 |
| RM1 | 2.43066472e-6 | 2.43066472e-6 | 0.249794 / 0.249794 |
| MNDO | 7.36875677e-6 | 7.36875688e-6 | 0.250000 / 0.250000 |
| PM3 | 3.02258991e-6 | 3.02259002e-6 | 0.249691 / 0.249691 |

Matching-time E+K/kinetic energies and final positions, velocities, charges and
forces agree between CPU and CUDA.
Each combined CPU/CUDA NVE section completes in 0.7–1.5 seconds on the tested
GH200 allocation. These are acceptance runtimes for tiny systems, not a
performance comparison. No continuous-time error bound, long-time trajectory agreement or
force-path device-residency claim follows from these sampled trajectories.

### Current force resources and performance

The [four-method force benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/perf/semiempirical/nddo_forces/README.md)
records CPU/CUDA complete forces at 3/12/24/48 atoms, cold and independently
warmed fixed/moving geometry, with exact executable/source hashes, controls,
per-call SCF counts, full standalone E/q/F and final resident vectors. Six
alternating before/after runs used one GH200 allocation and one CPU thread;
profiled runs are separate. This is prescribed geometry, not BOMD throughput.

CPU reuses the existing two density buffers. On both the local CPU and GH200,
720 allocation-instrumented calls preserve E/HOF/q/full forces and iteration
counts exactly; all 52 derivative-primitive rows remain allocation-free under
the C++ counter. Complete calls save `2 * iterations` allocations and
`16 * packed_size * iterations` requested bytes. At 48 atoms, moving calls
reduce cumulative requested bytes by 43.5–44.8%, while still making
1,232–2,688 C++ allocations per complete call. Direct library malloc is not
covered. Six-round elapsed-time measurements establish **no reliable CPU
end-to-end speedup**; lower allocation traffic is the accepted benefit.

| Method | 48-atom moving CPU median, before → after (ms) | CUDA public force after (ms) | CUDA resident force after (ms) |
| --- | ---: | ---: | ---: |
| AM1 | 40.871 → 40.736 | 29.790 | 29.801 |
| RM1 | 40.057 → 40.071 | 31.692 | 31.753 |
| MNDO | 39.569 → 39.328 | 29.801 | 29.462 |
| PM3 | 40.029 → 39.985 | 34.994 | 35.612 |

Medians pool three runs per revision, twenty warm calls per mode/run. Backend
SCF counts differ; these are complete-call measurements, not a kernel-only
speedup or a portable GPU advantage. The benchmark report contains the full
3–48 atom cold/fixed/moving table and iteration statistics.

For each method, a full-process Nsight capture verifies the **48-atom,
twenty-call moving resident force interval**: no H2D copies, only
4/8/24/56-byte D2H status blocks, no scientific-array retrieval, and zero
observed device allocation/release events or runtime allocator calls.
Device matrix copies remain D2D. Each trace reconstructs 169,924,475 bytes
peak/live dynamic-device allocation, with matched frees by capture end;
56 pinned bytes and 3,044 device-static bytes are separate. This includes
library allocations and is not a measure of reserved VRAM or method ownership.
The source and trace checks do not establish zero allocations at arbitrary
sizes, all host allocations, or absence of other-device faults.

Forces are checked against the CPU at `1e-6 eV / 1e-7 e / 1e-5 eV/Å`,
separately from the OpenMOPAC comparison.

### Gaps

- Elements beyond H/C/N/O in shipped SK / xTB tables (mio-1-1 P/S and
  xtb's all-element tables; GFN2 also has F, AM1 NDDO rows are broader).
- DFTB3 with ThreeOb has DampXH (γ^h) and Ewald γ. DFTB3 with MioSketch
  truncates γ at the Slater–Koster cutoff.
- The molecular on-site correction
  excludes periodic and spin-polarized calculations.
- TD-DFTB Casida supports closed-shell MioSketch at Γ and on insulating
  k-point meshes. DFTB3 supports neutral closed-shell molecular 3ob
  singlets. Mesh optical properties and open-shell references remain open,
  as do periodic 3ob response and 3ob triplets.
- Analytic (closed-form) Hessians anywhere in this chapter — all FD via
  `cpu::vib::Hessian`. xtb `--hess` is numerical too.
- CUDA AM1/RM1/MNDO/PM3 molecular E/q/ΔHf/analytic F and Evaluate composition are
  externally validated within neutral closed-shell CHNO FP64. Short MD,
  steepest descent, native line search, direct MD input edits and Python
  workflows and 10 fs NVE/time-step refinement pass the checks above.
  Longer-time stability, broader system/resource scaling and complete host
  allocator coverage are open.
  Stress, charged, non-CHNO and periodic requests reject. Open-shell support is limited to standalone AM1 as described above.
