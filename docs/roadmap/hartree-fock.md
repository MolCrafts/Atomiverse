# Hartree–Fock

Tutorial: [HF](../tutorial/ch02-rhf.md) · [open shell](../tutorial/ch03-open-shell.md) · [basis](../tutorial/ch04-basis-sets.md) · [SCF](../tutorial/ch18-scf-techniques.md).

Shares one SCF loop with [Kohn–Sham DFT](dft.md): the 2×2 product
{restricted, unrestricted} × {HF, KS}. Correlated post-HF lives in
[Post-Hartree–Fock](post-hf.md). Legend: [Roadmap index](index.md).

## Benchmark evidence

### Molecular RHF and UHF on CPU

The eight-thread x86_64 campaign compared energies and analytic gradients
with PySCF 2.15.1 across 23 workloads. The four CPU marks below use its
verified build receipt. See the
[inputs and tolerances](https://github.com/MolCrafts/Atomiverse/blob/420973073ca8031378cf09f992ca9ef8cb28af84/regressions/scf/hf-clean/REFERENCE.md).
The CUDA marks remain partial. Their numerical evidence comes from the
separate GH200 campaign described below.

Campaign `a96c63e4461d43e3a94c8e94443f843d`; profile `linux-x86_64-cpu8-performance`; tier `performance`.

Verified clean build from commit `420973073ca8031378cf09f992ca9ef8cb28af84`.
Source tree SHA-256 `fb4fbbeb19110d5faaca9ea584bdf8126dfe5bb3b800a91f41ca0f6a1db0694d`.
Binary SHA-256 `a06ae2d12356e89862eda4c767d4c89c65ab9fa34aa82bbc99c281006c6d8e4b`.

| Capability ID | Capability | CPU | CUDA | Evidence |
| --- | --- | :---: | :---: | --- |
| `hf.rhf.energy` | RHF molecular energy | ⚡ | ◐ | CPU numerical pass; CUDA outside this campaign |
|  | RHF symmetry occupations | ✓ | ○ | [evidence](../../python/tests/test_rhf_symmetry.py) |
|  | Molecular STO-3G H through Ar | ✓ | ○ | Cartesian contractions and RHF hydride energies and forces for F through Ar pinned to PySCF 2.15.1. [evidence](../../python/tests/test_scf.py) |
| `hf.rhf.gradient` | RHF analytic gradient | ⚡ | ◐ | CPU numerical pass; CUDA outside this campaign |
| `hf.uhf.energy` | UHF molecular energy | ⚡ | ◐ | CPU numerical pass; CUDA outside this campaign |
| `hf.uhf.gradient` | UHF analytic gradient | ⚡ | ◐ | CPU numerical pass; CUDA outside this campaign |

### Molecular ROHF on CPU

The CPU checkmarks for ROHF molecular energy (`hf.rohf.energy`) and analytic
gradient (`hf.rohf.gradient`) come from campaign
`d71a0d1461c146fea6e011d39267cd0e` (profile `linux-x86_64-cpu1-acceptance`).
It used commit `840d153e9` with `dirty=false` and `build_verified=true`.

| Capability ID | Capability | CPU | CUDA | Evidence |
| --- | --- | :---: | :---: | --- |
| `hf.rohf.energy` | ROHF molecular energy | ✓ | ○ | CPU numerical pass; CUDA numerical coverage pending |
| `hf.rohf.gradient` | ROHF analytic gradient | ✓ | ○ | CPU numerical pass; CUDA numerical coverage pending |

### GH200 acceptance and other HF evidence

Campaign `2f1b284cb0b74db1b52b9b82e632d6ec` used the
`linux-aarch64-cpu8-acceptance` profile at the acceptance tier
(`2026-10-26-gh200`). All 60 required numerical cells in its 20-row
matrix passed, including CUDA energies and analytic gradients for both
RHF and UHF. The frozen source was dirty and `build_verified=false`.
CUDA-only trace qualification remains incomplete. This campaign awards
no official marks.

The remaining catalogue entries retain their acceptance results and
separately reported checks.

| Capability ID | Capability | CPU | CUDA | Evidence |
| --- | --- | :---: | :---: | --- |
| `hf.ghf.energy` | GHF molecular energy | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `hf.ghf.gradient` | GHF analytic gradient | ◐ | ○ | CPU numerical pass; CUDA numerical coverage pending; official source/build qualification incomplete |
| `hf.complex.energy` | Complex spinor HF / X2C | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Public complex-spinor oracle/engine adapters remain to be migrated. |
| `hf.dhf.energy` | Dirac Coulomb HF | ✓ | ○ | Full point-nucleus Dirac–Coulomb for s and p shells. He, HF and the HF dimer in 6-31G agree with PySCF 2.15.1 within 1e-8 Ha. [evidence](../../tests/cpu/scf/internal/test_dhf.cpp) |
| `hf.delta_scf` | Delta-SCF / MOM / IMOM | ◐ | ◐ | CPU and CUDA STO-3G energies, spin occupations and densities checked against PySCF 2.15.1 for N₂ and water. Live benchmark migration pending. |
| `hf.delta_scf.lowdin` | Excited UHF Löwdin charge and spin | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Compared with PySCF 2.15.1 populations. |
|  | Ground-state RHF and UHF Mulliken charge and spin in Python | ✓ | ○ | RHF.mulliken() and UHF.mulliken() with PySCF 2.15.1, including spherical cc-pVDZ for H and O. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/mulliken-ground) |
| `hf.rhf.hessian` | RHF analytic Hessian | ✓ | ○ | Cartesian RHFHessian against PySCF 2.15.1, including water frequencies and a 16-water chain. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations) Cartesian and real spherical RHF Hessians. PySCF 2.15.1 water, def2-SVP. [evidence](../../python/tests/test_uhf_hessian.py) Contracted spin-free X2C-1e in Cartesian 6-31G for HCl and water, including relaxed orbital response. [evidence](../../python/tests/test_rhf_hessian.py) [evidence](../../tests/cpu/scf/internal/test_cphf_pack.cpp) |
|  | DHF point-nucleus analytic forces | ✓ | ○ | Full Coulomb interaction for s and p shells. At the stationary PySCF 2.15.1 density for tilted HF/STO-3G, the energy and all six force components agree with the reference. [evidence](../../tests/cpu/scf/internal/test_dhf.cpp) |
|  | DHF Gaussian nuclei | ✓ | ○ | All-electron s and p shells, point nuclear repulsion, LL–LL and SS–LL. PySCF 2.15.1 HCl/6-31G spinor attraction and total energy. [evidence](../../tests/cpu/scf/test_dhf.cpp) |
|  | DHF Gaunt | ✓ | ○ | DHF.set_gaunt(True) adds magnetic direct and exchange terms to the default Dirac–Coulomb model described below. PySCF 2.15.1 point HF/STO-3G, SSLL, no retardation. [evidence](../../python/tests/test_dhf.py) Gaunt energies use SSLL by default. Explicit with_ssss=True includes the small-component Coulomb and exchange terms. Analytic forces require Gaunt disabled. [evidence](../../tests/cpu/scf/internal/test_dhf_jk.cpp) |
|  | RHF dipole and traceless quadrupole via Python Evaluate | ✓ | ○ | MultipoleObserver at the nuclear charge centre, PySCF 2.15.1 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties) |
| `hf.uhf.hessian` | UHF analytic Hessian | ✓ | ○ | CPU spin-resolved nuclear response agrees with PySCF 2.15.1 for the doublet water cation in def2-SVP. CUDA numerical coverage and source/build qualification remain pending. [evidence](../../python/tests/test_uhf_hessian.py) PySCF 2.15.1 full matrices for Cartesian STO-3G triplet CH₂ and doublet OH and spherical def2-SVP doublet water cation, within 1e-6 Ha/Bohr². [evidence](../../tests/cpu/scf/internal/test_ucphf_pack.cpp) |
| `hf.rohf.hessian` | ROHF finite-difference Hessian | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; No native PySCF ROHF Hessian; numerical-oracle scope must be explicit in future rows. |
| `hf.polarizability` | RHF static polarizability | ◐ | ◐ | CPU C++ and Python response checked against PySCF 2.15.1 finite fields for water, H₂ and Ar through f shells (1e−5 a.u.). CUDA C++ and Python use dense device CPHF. Official benchmark qualification pending. |
|  | UHF static polarizability | ✓ | ○ | [evidence](../../python/tests/test_uhf_polarizability.py) |
|  | RHF atomic polar tensors | ✓ | ○ | [evidence](../../python/tests/test_rhf_hessian.py) |
| `hf.stability` | HF stability analysis | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Noncollinear H3 does not substitute for general stability-analysis rows. Real UHF internal, complex and spin-mixing minima for integer occupations and exact J/K without continuum solvent. Broader stability coverage remains open. [evidence](../../python/tests/test_uhf_stability.py) Real ROHF internal stability with shared spatial rotations and exact J/K in vacuum. External ROHF stability remains open. [evidence](../../python/tests/test_rohf_stability.py) |
|  | def2-mTZVP orbital basis | ✓ | ○ | Spherical H–Yb, Hf–Rn and Th–Lr orbitals. PySCF 2.15.1 overlap spectra and PBE energies include HI and Th⁴⁺ with small cores. [evidence](../../python/tests/test_scf.py) |
| `hf.periodic.gamma` | Gamma-point periodic RHF | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Periodic lattice/truncation model and independent oracle not migrated. |
| `hf.periodic.krhf` | k-point RHF | ✓ | ◐ | CUDA benchmark qualification remains open. CPU full-mesh FFTDF energies and integer forces checked against PySCF 2.15.1. Nested CUDA smearing remains open. [evidence](../../python/tests/test_kpoint_hf.py) CPU analytic stress at integer filling, including tilted cells, checked against PySCF 2.15.1 cell-energy derivatives. [evidence](../../python/tests/test_kpoint_hf_stress.py) |
| `hf.periodic.kuhf` | k-point UHF | ✓ | ◐ | Standalone CPU and CUDA Frame runs checked on three H₂/STO-3G cases against PySCF 2.15.1. CPU unequal-spin FFTDF forces checked at Γ and ±1/4 against PySCF 2.15.1. CUDA has standalone energy coverage. [evidence](../../python/tests/test_kpoint_hf.py) CPU analytic stress at unequal spin populations, including tilted cells, checked against PySCF 2.15.1 cell-energy derivatives. [evidence](../../python/tests/test_kpoint_hf_stress.py) |
| `hf.diis` | DIIS | ✓ | ◐ | CPU RHF history depths 2 and 8 with starts 1 and 4 checked against PySCF 2.15.1. CUDA numerical coverage pending. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf) Eight-slot RHF also checks displaced water chains and reports the accepted commutator norm. [evidence](../../python/tests/test_hf_bindings.py) |
| `hf.damping` | Linear damping | ✓ | ○ | RHF density damping with PySCF energy checks on water and a 16-water chain. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf/damping) Analytic gradients checked at damping 0 and 0.1 on both systems and capped H₂. |
| `hf.level_shift` | Level shift | ✓ | ◐ | RHF core-guess updates and converged water energies against PySCF 2.15.1. CUDA qualification pending. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf) |
| `hf.soscf` | SOSCF | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Second-order convergence rows not migrated. |
| `hf.orthogonalization` | Canonical orthogonalization | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Linear-dependence threshold/canonical pruning rows not migrated. |
| `hf.guess` | Hcore / MINAO initial guesses | ✓ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Missing auxiliary data trigger a Hcore warning with Z. F lacks a target STO-3G entry. The paired CPU/CUDA replay covers twelve STO-3G MINAO cases through O. The explicit O2 Hcore control is CPU-only. Official initial-density rows remain pending. CPU UHF initial_density exposes spin seeds and optional overlap. PySCF 2.15.1 pins cover F and Ne through Cl. CPU MINAO uses occupied ANO-RCC columns for H through Cl. CUDA auxiliary data cover H through F, with STO-3G targets through O. CPU UHF projects MINAO onto full-rank spherical targets. PySCF 2.15.1 checks def2-SVP seeds and occupied states for five and sixteen OH radicals. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uhf/oh-chain) Update superseding the F target limit above: the CPU STO-3G target now spans H through Ar, independently of MINAO auxiliary data through Cl. CPU RHF and UHF expose Hcore and MINAO densities and overlap. PySCF 2.15.1 pins cover neutral occupied ANO-RCC projections through Cl, including full-rank spherical targets, first energies and the two triplet O2 roots. ECP targets and spherical rank loss use Hcore. CUDA numerical coverage remains partial. [evidence](../../tests/cpu/scf/test_rhf.cpp) |
|  | Superposition of atomic potentials (SAP) initial guess | ✓ | ○ | All-electron molecular grid, real centers through Z=86. Water 6-31G density, occupied projector and first energy against analytic PySCF 2.15.1 sapgrasplarge. [evidence](../../tests/cpu/scf/test_mean_field_guess.cpp) |
|  | Extended Hückel initial guess | ✓ | ○ | Full-AO VSIP model for H through Ar, s/p/d. Water 6-31G density, occupied projector and first energy against PySCF 2.15.1 with the same Wolfsberg–Helmholz matrix. [evidence](../../tests/cpu/scf/test_mean_field_guess.cpp) |
| `hf.aspc` | ASPC density prediction | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Independent trajectory warm-start rows not migrated. |
|  | AO cross-overlap and orbital projection | ✓ | ○ | [evidence](../../tests/cpu/scf/test_orbital_projection.cpp) |
| `hf.spin_square` | Spin squared analysis | ✓ | ○ | CPU numerical pass; CUDA numerical coverage pending |
| `hf.spherical` | Spherical AO transformations | ◐ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; PySCF pins cover s through g coefficients and contracted spherical g blocks. Standalone live transformation rows remain pending. CPU coefficients through h and selected contracted pure h quartet values and derivatives have PySCF pins. Public h basis input and live transformation checks remain pending. [evidence](../../tests/cpu/scf/internal/test_cart2sph.cpp) |
| `hf.ri_j` | RI-J | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Auxiliary basis and matched RI model not migrated. |
| `hf.ri_jk` | RI-JK | ✓ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Auxiliary basis and matched RI model not migrated. Molecular RHF and UHF energies and analytic forces with def2-universal-jkfit, including auxiliary response. PySCF 2.15.1 water, cation and OH pins. [evidence](../../python/tests/test_hf_ri_jk_forces.py) These results supersede the pending CPU qualification above and the SCF-only note in section 3 for RI-JK. RI-J forces remain unsupported. |
| `hf.cfmm` | CFMM-J | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; CFMM accuracy/resource/scaling rows not migrated. Real GHF spin-summed J and all four exchange blocks checked against direct integrals. Broader basis and scaling qualification remains open. [evidence](../../tests/cpu/scf/stages/test_fock_stage.cpp) |
| `hf.native_rys` | Native Rys ERI | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; CPU quartets through four g shells and first derivatives use up to nine roots. Live integral and resource rows remain pending. CPU Rys quadrature through 11 roots includes contracted hhhh, hhhg and ghgh integral and first derivative pins. Public h basis input and live resource checks remain pending. [evidence](../../tests/cpu/scf/test_rys_eri.cpp) |
| `hf.device_eri` | Device ERI | ○ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; not implemented; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Hermite tiles through g have CPU Rys comparisons and contracted PySCF pins. RHF selects Cartesian or spherical g on ZnH2. Standalone live integral and resource checks remain pending. |
| `hf.ecp` | Effective core potentials | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Public CPU RHF energies and electron counts for I₂ and AuH checked against PySCF 2.15.1. Live campaign and force qualification remain pending. |
| `hf.x2c` | X2C one-electron | ✓ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Relativistic Hamiltonian/gradient rows not migrated. Contracted spin-free UHF X2C-1e energies and analytic forces for Cl·HCl and H₂O⁺ in Cartesian 6-31G* agree with PySCF 2.15.1. [evidence](../../python/tests/test_scf.py) CPU RHF supports analytic Hessians with contracted spin-free X2C-1e. [evidence](../../tests/cpu/scf/internal/test_x2c_hessian.cpp) |
| `hf.diagonalization` | SCF diagonalization | ◐ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Molecular SCF rows do not replace eigen residual, orthogonality and shared-capacity boundary tests. |
| `hf.ghf.direct_spinor` | Direct-SCF spinor GHF | ✓ | ○ | Contracted X2C-1e or nonrelativistic core, direct complex J/K and energy [evidence](../../tests/cpu/scf/internal/test_spinor_jk.cpp) |

## 1. Molecular Hartree–Fock

| Capability | Public implementation notes |
| --- | --- |
| RHF | `cpu::scf::RHF::calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. ADC, direct RPA, BSE, GF2, and EOM are not members. CUDA `cuda::scf::RHF` : `cuda::Driver<scf::Phase>` (fock, mix, diagonalize, density, check); `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. `calc_energy(Frame&)` overwrites `kEnergy` [eV]; `calc_energy(const Frame&)` writes nothing (`scf.hf.kernel`, `energy_elec`, `energy_tot` on `energy()` [Ha]); device Fock/density/CDIIS. STO-3G l ≤ 1: `launch_1e_integrals_sp` / `launch_eri_sp` energy and `launch_rhf_forces_sp` forces. Ragged shells use device Hermite tiles through g, with shell-local transforms for spherical bases. No host ERI fill. Both backends enforce fixed-site reflection zeros for isolated RHF at roundoff precision. `calc_energy(const Frame&)` on H2/STO-3G and H2O/STO-3G is pinned in `scf/rhf` section `sto3g_const` (`energy()` [Ha]; the Frame is unchanged). |
| UHF | `cpu::scf::UHF{basis, n_alpha, n_beta, charge}` : `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. CUDA `cuda::scf::UHF{basis, n_alpha, n_beta, charge}` : `cuda::Driver<scf::Phase>` with `calc_energy(Frame&)` / `calc_forces(Frame&)` only (no const overload). `calc_energy` writes `kEnergy` [eV]; `calc_forces` returns `GradientResult` and writes `kAtom_f*` [eV/Å]. Device Fock, density, CDIIS, and `launch_uhf_forces_sp` for STO-3G l ≤ 1. The device start is the spin-averaged MINAO density (`UHF.init_guess_by_minao`; H through O in the STO-3G target table). The separate F auxiliary entry does not supply F/STO-3G. Triplet O₂ reaches PySCF’s MINAO solution. Outside STO-3G l ≤ 1 the device call throws (`launch_eri_sp`) — no host-ERI fill. `CCSD<UHF>::eom_sf_ccsd`, `SfTDA<UHF>::solve`, and `SfTDHF<UHF>::solve` are not members |
| ROHF | Guest–Saunders. `ROHF::calc_energy` / `forces`. Correlation is `MP2<ROHF>::calc_energy`, not a member |
| GHF | Real two-component. `GHF::calc_energy` / `forces` |
| Complex / spinor HF | [Direct spinor GHF](../tutorial/methods/scf-ghf.md#direct-complex-spinor-energy) with `atv.scf.ComplexGHF` or `cpu::scf::ComplexGHF`. Both core choices stream nonrelativistic shell quartets and update J/K from density differences. The criterion checks two successive energy changes and the current unmixed occupied–virtual Fock norm. Full Frame, energy only. |
| Dirac–Coulomb HF | [Four-component `cpu::scf::DHF`](../tutorial/ch03-open-shell.md#point-nucleus-forces) requires the full Frame and supports only s and p shells. By default, point nuclei without Gaunt include (SS\|SS). A nonempty `nuclear_exponents` map selects Gaussian nuclei for listed elements. Gaussian nuclei or Gaunt terms default to (LL\|LL) and (SS\|LL). Set `with_ssss=True` to include (SS\|SS) or `False` to omit it without a correction. Either choice supports `set_gaunt(True)` for magnetic direct and exchange terms without retardation. Analytic forces require an empty exponent map, (SS\|SS) and Gaunt disabled. The SCF criterion checks two successive energy changes and the unmixed occupied–virtual Fock norm. `energy()` returns Hartree. `calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` in Frame units. The const Frame overload leaves the Frame unchanged. `calc_forces(Frame&)` overwrites energy and forces. Nested DHF adds energy and, when requested, forces to the existing Frame values. |
| ΔSCF / MOM / IMOM | `UHF::delta_scf(Frame&, from, to, MomStyle)` |
| RHF analytic gradient | `RHF::calc_forces(Frame&)` and `cuda::scf::RHF::calc_forces`. Uniform STO-3G s/p keeps `launch_rhf_forces_sp`. Ragged all-electron bases through g use direct derivative contraction. See [`scf/rhf/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf/REFERENCE.md). |
| UHF / ROHF / GHF analytic gradient | `calc_forces(Frame&)`. CUDA UHF uses `launch_uhf_forces_sp` on STO-3G l ≤ 1 (same envelope as the energy). ROHF and GHF gradients stay on the CPU |
| RHF / UHF analytic Hessian | CPHF: `Hessian<RHF>::run(Frame&)` / `Hessian<UHF>::run(Frame&)` (`pyscf.hessian.rhf` / `uhf`) |
| ROHF Hessian | `Hessian<ROHF>::run(Frame&)` — `central_difference_nuclear_hessian` of `calc_forces` (not CPHF; PySCF has no `hessian.ROHF`) |
| RHF static polarizability | C++ `Polarizability<RHF>::run()` after `RHF::calc_energy(frame)`. CUDA C++ `RHF::polarizability(frame)`. Python `RHF.polarizability(frame)` or `CudaRHF.polarizability(frame)` runs RHF once and returns a 3 × 3 tensor in atomic units. |
| Stability analysis | `Stability<RHF>::run` after `RHF::calc_energy` (Seeger–Pople). Not an SCF method |

### Gaps

- CUDA RHF kernels handle all-electron Cartesian and spherical shells through g. Public g energy and gradient rows use spherical def2-TZVPPD on ZnH⁺ and ZnH₂. ZnH₂ also has Cartesian energy and gradient rows using `def2-TZVPPD-Cartesian` (119 AOs versus 101 spherical). The dense solver requires the Cartesian AO count raised to the fourth power to fit a signed 32-bit index. Def2-ECP rows are rejected. CUDA UHF requires uniform STO-3G s/p. KS, ROHF, GHF, and complex spinor HF remain outside this coverage.
- ROHF rejects SOSCF and level shifts. GHF rejects FCI and SOSCF. For canonical all-electron MP2 energies on real GHF spinors, see [GMP2](post-hf.md).
- Post-HF, continuum solvent, and CPHF response are not `MeanFieldMethod` members. SCF entries are `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. Beside that: `ADC<RHF>::adc2` / `adc2x` / `ip_adc2` / `cvs_ip_adc2` / `ea_adc2`, `DirectRPA<RHF>::run`, `BSE<RHF>::solve`, `GF2<RHF>::solve`, `G0W0<RHF>::run`, `Stability<RHF>::run`, `TDA<RHF>::solve`, `TDHF<RHF>::solve`, `CISD<RHF>::solve`, `CCSD<RHF>::eom_ee_ccsd` / `eom_ip_ccsd` / `eom_ea_ccsd`, `CC2<RHF>::eom_cc2`, `CCSD<UHF>::eom_sf_ccsd`, `SfTDA<UHF>::solve`, `SfTDHF<UHF>::solve`, `MP2<Method>::calc_energy`, `WithSolvent<Method>::calc_energy`, `Hessian<RHF|UHF|ROHF>::run`, `Polarizability<RHF>::run`.

## 2. Periodic Hartree–Fock

| Capability | Public implementation notes |
| --- | --- |
| Γ-point periodic RHF | Truncated lattice; `RHF.periodic`; short-range erfc gate |
| k-point periodic RHF | CPU `KRHF` supports full-mesh all-electron FFTDF with s and p functions on an orthorhombic cell. Integer filling gives analytic fixed-cell forces and checks both energy and the orbital gradient. Positive widths check free energy and occupations and supply energy only. CUDA uses s functions and FP64 graph replay. Nested CUDA requires integer filling. See [k-point HF](../tutorial/methods/scf-periodic-hf.md#periodic-kpoint-hf). |
| k-point UHF periodic HF | CPU `KUHF` accepts mesh-total spin populations and the same basis, cell and FFT settings as `KRHF`. It computes integer-occupation energies and analytic forces with the spin-summed Coulomb density and separate exchange matrices. Both CPU drivers accumulate energy and requested forces in a parent run. Standalone CUDA uses static s-shell assembly and FP64 graph replay with device convergence. |

PW/GPW product paths are semi-local DFT — see [DFT § Periodic](dft.md#4-periodic-kohnsham).

## 3. SCF infrastructure

| Capability | Public implementation notes |
| --- | --- |
| DIIS | Device CDIIS |
| Linear damping |  |
| Level shift (Saunders–Hillier) |  |
| SOSCF |  |
| Canonical orthogonalization |  |
| Hcore / MINAO guess | CPU MINAO uses occupied ANO-RCC columns for H through Cl on Cartesian all-electron packs. CUDA supports H through F auxiliary data and separately requires an STO-3G target (H through O). `InitGuess::Auto`, the RHF default, selects Hcore for unsupported packs; `InitGuess::MINAO` refuses them. CPU UHF defaults to Hcore. The projected trace can differ from the molecular electron count. |
| ASPC density predictor | AIMD warm start |
| ⟨S²⟩ analysis |  |
| Spherical (pure) AO | CPU and CUDA RHF use `CartToSph` through g. CUDA normalizes columns in the device overlap metric and transforms each ERI shell block before storage. |
| RI-J / RI-JK | def2-universal JKFIT; SCF only |
| CFMM-J | `Coulomb::CFMM` |
| Native Rys ERI (l ≤ 4) | CPU s/p/d/f/g values and first derivatives. ZnH⁺ and ZnH₂ with def2-TZVPPD exercised through RHF energy and forces against PySCF 2.15.1. |
| Device ERI | Uniform STO-3G s/p uses `launch_eri_sp`. Ragged shells use McMurchie–Davidson tiles through g and Boys orders through 17 for derivatives. |
| ECP | Semi-numerical forces |
| x2c-1e | `cpu::scf::RHF::calc_forces(Frame&)` with `set_x2c(true)` returns `GradientResult` and writes `kAtom_fx/fy/fz` [eV/Å] and `kEnergy` [eV] (`energy()` stays [Ha]). Molecular RHF: H2/STO-3G, H2O/6-31G, HCl/6-31G. An isolated atom is `RHF::calc_energy` only (Ar/def2-TZVP). `Hessian<RHF>::run` supports contracted spin-free X2C-1e. `Hessian<UHF>::run` rejects X2C. Both analytic Hessians exclude density fitting. No `x2c` on `cuda::scf::RHF`. Tutorial: [basis sets](../tutorial/ch04-basis-sets.md#nuclear-forces) |
| Diagonalization | LAPACK / cuSOLVER |

**Bases:** STO-3G, 6-31G, 6-31G\*, 6-31+G\*, def2-SVP, def2-TZVP, def2-TZVPPD, aug-cc-pVDZ, cc-pVDZ.
STO-3G, the Pople sets and def2-TZVPPD-Cartesian are Cartesian. def2-SVP, def2-TZVP, def2-TZVPPD, aug-cc-pVDZ, and
cc-pVDZ are spherical. cc-pVDZ is tabulated for H and O.
