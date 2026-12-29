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
| `hf.dhf.energy` | Dirac Coulomb HF | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Relativistic molecular rows not migrated. |
| `hf.delta_scf` | Delta-SCF / MOM / IMOM | ◐ | ◐ | CPU and CUDA STO-3G energies, spin occupations and densities checked against PySCF 2.15.1 for N₂ and water. Live benchmark migration pending. |
| `hf.delta_scf.lowdin` | Excited UHF Löwdin charge and spin | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Compared with PySCF 2.15.1 populations. |
|  | Ground-state RHF and UHF Mulliken charge and spin in Python | ✓ | ○ | RHF.mulliken() and UHF.mulliken() with PySCF 2.15.1, including spherical cc-pVDZ for H and O. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/mulliken-ground) |
| `hf.rhf.hessian` | RHF analytic Hessian | ✓ | ○ | Cartesian RHFHessian against PySCF 2.15.1, including water frequencies and a 16-water chain. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations) Cartesian and real spherical RHF Hessians. PySCF 2.15.1 water, def2-SVP. [evidence](../../python/tests/test_uhf_hessian.py) |
|  | RHF dipole and traceless quadrupole via Python Evaluate | ✓ | ○ | MultipoleObserver at the nuclear charge centre, PySCF 2.15.1 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties) |
| `hf.uhf.hessian` | UHF analytic Hessian | ✓ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Independent live CPHF Hessian rows not migrated. Spin-resolved nuclear response. PySCF 2.15.1 doublet water cation, def2-SVP. [evidence](../../python/tests/test_uhf_hessian.py) |
| `hf.rohf.hessian` | ROHF finite-difference Hessian | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; No native PySCF ROHF Hessian; numerical-oracle scope must be explicit in future rows. |
| `hf.polarizability` | RHF static polarizability | ◐ | ◐ | CPU C++ and Python response checked against PySCF 2.15.1 finite fields for water, H₂ and Ar through f shells (1e−5 a.u.). CUDA C++ and Python use dense device CPHF. Official benchmark qualification pending. |
|  | UHF static polarizability | ✓ | ○ | [evidence](../../python/tests/test_uhf_polarizability.py) |
|  | RHF atomic polar tensors | ✓ | ○ | [evidence](../../python/tests/test_rhf_hessian.py) |
| `hf.stability` | HF stability analysis | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Noncollinear H3 does not substitute for general stability-analysis rows. Real UHF internal, complex and spin-mixing minima for integer occupations and exact J/K without continuum solvent. Broader stability coverage remains open. [evidence](../../python/tests/test_uhf_stability.py) |
| `hf.periodic.gamma` | Gamma-point periodic RHF | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Periodic lattice/truncation model and independent oracle not migrated. |
| `hf.periodic.krhf` | k-point RHF | ◐ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Standalone Fermi filling has a paired PySCF 2.15.1 client. Nested CUDA smearing and benchmark qualification remain open. |
| `hf.periodic.kuhf` | k-point UHF | ◐ | ◐ | Standalone CPU and CUDA Frame runs checked on three H₂/STO-3G cases against PySCF 2.15.1. Benchmark migration remains open. |
| `hf.diis` | DIIS | ✓ | ◐ | CPU RHF history depths 2 and 8 with starts 1 and 4 checked against PySCF 2.15.1. CUDA numerical coverage pending. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf) Eight-slot RHF also checks displaced water chains and reports the accepted commutator norm. [evidence](../../python/tests/test_hf_bindings.py) |
| `hf.damping` | Linear damping | ✓ | ○ | RHF density damping with PySCF energy checks on water and a 16-water chain. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf/damping) Analytic gradients checked at damping 0 and 0.1 on both systems and capped H₂. |
| `hf.level_shift` | Level shift | ✓ | ◐ | RHF core-guess updates and converged water energies against PySCF 2.15.1. CUDA qualification pending. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf) |
| `hf.soscf` | SOSCF | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Second-order convergence rows not migrated. |
| `hf.orthogonalization` | Canonical orthogonalization | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Linear-dependence threshold/canonical pruning rows not migrated. |
| `hf.guess` | Hcore / MINAO initial guesses | ✓ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Missing auxiliary data trigger a Hcore warning with Z. F lacks a target STO-3G entry. The paired CPU/CUDA replay covers twelve STO-3G MINAO cases through O. The explicit O2 Hcore control is CPU-only. Official initial-density rows remain pending. CPU UHF initial_density exposes spin seeds and optional overlap. PySCF 2.15.1 pins cover F and Ne through Cl. CPU MINAO uses occupied ANO-RCC columns for H through Cl. CUDA auxiliary data cover H through F, with STO-3G targets through O. CPU UHF projects MINAO onto full-rank spherical targets. PySCF 2.15.1 checks def2-SVP seeds and occupied states for five and sixteen OH radicals. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uhf/oh-chain) Update superseding the F target limit above: the CPU STO-3G target now spans H through Ar, independently of MINAO auxiliary data through Cl. CPU RHF and UHF expose Hcore and MINAO densities and overlap. PySCF 2.15.1 pins cover neutral occupied ANO-RCC projections through Cl, including full-rank spherical targets, first energies and the two triplet O2 roots. ECP targets and spherical rank loss use Hcore. CUDA numerical coverage remains partial. [evidence](../../tests/cpu/scf/test_rhf.cpp) |
| `hf.aspc` | ASPC density prediction | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Independent trajectory warm-start rows not migrated. |
| `hf.spin_square` | Spin squared analysis | ✓ | ○ | CPU numerical pass; CUDA numerical coverage pending |
| `hf.spherical` | Spherical AO transformations | ◐ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; PySCF pins cover s through g coefficients and contracted spherical g blocks. Standalone live transformation rows remain pending. |
| `hf.ri_j` | RI-J | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Auxiliary basis and matched RI model not migrated. |
| `hf.ri_jk` | RI-JK | ✓ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Auxiliary basis and matched RI model not migrated. Molecular RHF and UHF energies and analytic forces with def2-universal-jkfit, including auxiliary response. PySCF 2.15.1 water, cation and OH pins. [evidence](../../python/tests/test_hf_ri_jk_forces.py) These results supersede the pending CPU qualification above and the SCF-only note in section 3 for RI-JK. RI-J forces remain unsupported. |
| `hf.cfmm` | CFMM-J | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; CFMM accuracy/resource/scaling rows not migrated. Real GHF spin-summed J and all four exchange blocks checked against direct integrals. Broader basis and scaling qualification remains open. [evidence](../../tests/cpu/scf/stages/test_fock_stage.cpp) |
| `hf.native_rys` | Native Rys ERI | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; CPU quartets through four g shells and first derivatives use up to nine roots. Live integral and resource rows remain pending. |
| `hf.device_eri` | Device ERI | ○ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; not implemented; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Hermite tiles through g have CPU Rys comparisons and contracted PySCF pins. RHF selects Cartesian or spherical g on ZnH2. Standalone live integral and resource checks remain pending. |
| `hf.ecp` | Effective core potentials | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Public CPU RHF energies and electron counts for I₂ and AuH checked against PySCF 2.15.1. Live campaign and force qualification remain pending. |
| `hf.x2c` | X2C one-electron | ◐ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Relativistic Hamiltonian/gradient rows not migrated. |
| `hf.diagonalization` | SCF diagonalization | ◐ | ◐ | CPU numerical coverage pending; CUDA numerical coverage pending; required coverage incomplete; numerical evidence missing or failed; official source/build qualification incomplete; Molecular SCF rows do not replace eigen residual, orthogonality and shared-capacity boundary tests. |
| `hf.ghf.direct_spinor` | Direct-SCF spinor GHF | ○ | ○ | CPU numerical coverage pending; CUDA numerical coverage pending; not implemented |

## 1. Molecular Hartree–Fock

| Capability | Public implementation notes |
| --- | --- |
| RHF | `cpu::scf::RHF::calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. ADC, direct RPA, BSE, GF2, and EOM are not members. CUDA `cuda::scf::RHF` : `cuda::Driver<scf::Phase>` (fock, mix, diagonalize, density, check); `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. `calc_energy(Frame&)` overwrites `kEnergy` [eV]; `calc_energy(const Frame&)` writes nothing (`scf.hf.kernel`, `energy_elec`, `energy_tot` on `energy()` [Ha]); device Fock/density/CDIIS. STO-3G l ≤ 1: `launch_1e_integrals_sp` / `launch_eri_sp` energy and `launch_rhf_forces_sp` forces. Ragged shells use device Hermite tiles through g, with shell-local transforms for spherical bases. No host ERI fill. Both backends enforce fixed-site reflection zeros for isolated RHF at roundoff precision. `calc_energy(const Frame&)` on H2/STO-3G and H2O/STO-3G is pinned in `scf/rhf` section `sto3g_const` (`energy()` [Ha]; the Frame is unchanged). |
| UHF | `cpu::scf::UHF{basis, n_alpha, n_beta, charge}` : `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. CUDA `cuda::scf::UHF{basis, n_alpha, n_beta, charge}` : `cuda::Driver<scf::Phase>` with `calc_energy(Frame&)` / `calc_forces(Frame&)` only (no const overload). `calc_energy` writes `kEnergy` [eV]; `calc_forces` returns `GradientResult` and writes `kAtom_f*` [eV/Å]. Device Fock, density, CDIIS, and `launch_uhf_forces_sp` for STO-3G l ≤ 1. The device start is the spin-averaged MINAO density (`UHF.init_guess_by_minao`; H through O in the STO-3G target table). The separate F auxiliary entry does not supply F/STO-3G. Triplet O₂ reaches PySCF’s MINAO solution. Outside STO-3G l ≤ 1 the device call throws (`launch_eri_sp`) — no host-ERI fill. `CCSD<UHF>::eom_sf_ccsd`, `SfTDA<UHF>::solve`, and `SfTDHF<UHF>::solve` are not members |
| ROHF | Guest–Saunders. `ROHF::calc_energy` / `forces`. Correlation is `MP2<ROHF>::calc_energy`, not a member |
| GHF | Real two-component. `GHF::calc_energy` / `forces` |
| Complex / spinor HF | `cpu::scf::ComplexGHF` : `cpu::Driver<scf::Phase>` + `cpu::HF` (not `MeanFieldMethod`). Stages fock, mix, diagonalize, density, check. Mix is CDIIS on the spin-orbital Fock (`hf.get_fock`). Two successive absolute energy changes are a Criterion on `ConvergenceMetrics`; `Driver::converged()` is the verdict. The method does not assign convergence. `ComplexGHF{basis, charge = 0, tol = 1e-10, max_iter = 80, x2c = true}` : `calc_energy(Frame&)` / `calc_energy(const Frame&)`. `x2c` is fixed at construction: true is spin-orbital X2C-1e (`SpinOrbitalX2CHelper.get_hcore` / `_x2c1e_get_hcore`, `GHF.x2c1e`, `xuncontract=False`); false is non-relativistic complex GHF (`GHF.get_hcore`, block-diagonal T+V). Overlap is `GHF.get_ovlp`. Two-electron integrals stay non-relativistic (`GHF.get_jk` / `get_veff` on the dense ERI). Occupation is `GHF.get_occ` and `hf.make_rdm1`. Energy is `hf.energy_elec` + `hf.energy_tot`. The loop is `hf.kernel`. `calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV]; `calc_energy(const Frame&)` writes nothing; `energy()` [Ha]; `iterations()`. CPU `requires_full_frame()` is true. Nested `on(phase).add` accumulates energy. X2C shells with l > 3 throw `complex_ghf_ao_lgt3`. `provides_force()` is false; `calc_forces(Frame&)` throws `complex_ghf_nuclear_forces` (PySCF `GHF.nuc_grad_method` and `x2c.SCF.nuc_grad_method` are unimplemented). No device path. Four-component Dirac–Coulomb is `cpu::scf::DHF` : `cpu::Driver<scf::Phase>` + `cpu::HF` (not `MeanFieldMethod`). Stages fock, mix, diagonalize, density, check. Mix is CDIIS on the 4-component Fock (`hf.get_fock`). Two successive absolute energy changes are a Criterion on `ConvergenceMetrics`; `Driver::converged()` is the verdict. The method does not assign convergence. `DHF{basis, charge = 0, tol = 1e-10, max_iter = 80}` : `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. Core is `DHF.get_hcore` / `get_ovlp` (j-adapted spinors). Coulomb is `get_jk_coulomb` at (LL|LL)+(SS|LL) (`_call_veff_llll` / `_call_veff_ssll`); (SS|SS) is not assembled; no Gaunt or Breit. Occupation is `DHF.get_occ` and `hf.make_rdm1`. Energy is `dhf.energy_elec` + `hf.energy_tot`. The loop is `DHF.kernel` calling `hf.kernel`. `calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV]; `calc_energy(const Frame&)` writes nothing; `energy()` [Ha]; `iterations()`. CPU `requires_full_frame()` is true. Nested `on(phase).add` accumulates energy. l > 1 throws `dhf_ao_lgt1`. `provides_force()` is false; `calc_forces(Frame&)` throws `dhf_nuclear_forces`. No device path. Tutorial: [open shell](../tutorial/ch03-open-shell.md) |
| ΔSCF / MOM / IMOM | `UHF::delta_scf(Frame&, from, to, MomStyle)` |
| RHF analytic gradient | `RHF::calc_forces(Frame&)` and `cuda::scf::RHF::calc_forces`. Uniform STO-3G s/p keeps `launch_rhf_forces_sp`. Ragged all-electron bases through g use direct derivative contraction. See [`scf/rhf/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf/REFERENCE.md). |
| UHF / ROHF / GHF analytic gradient | `calc_forces(Frame&)`. CUDA UHF uses `launch_uhf_forces_sp` on STO-3G l ≤ 1 (same envelope as the energy). ROHF and GHF gradients stay on the CPU |
| RHF / UHF analytic Hessian | CPHF: `Hessian<RHF>::run(Frame&)` / `Hessian<UHF>::run(Frame&)` (`pyscf.hessian.rhf` / `uhf`) |
| ROHF Hessian | `Hessian<ROHF>::run(Frame&)` — `central_difference_nuclear_hessian` of `calc_forces` (not CPHF; PySCF has no `hessian.ROHF`) |
| RHF static polarizability | C++ `Polarizability<RHF>::run()` after `RHF::calc_energy(frame)`. CUDA C++ `RHF::polarizability(frame)`. Python `RHF.polarizability(frame)` or `CudaRHF.polarizability(frame)` runs RHF once and returns a 3 × 3 tensor in atomic units. |
| Stability analysis | `Stability<RHF>::run` after `RHF::calc_energy` (Seeger–Pople). Not an SCF method |

### Gaps

- CUDA RHF kernels handle all-electron Cartesian and spherical shells through g. Public g energy and gradient rows use spherical def2-TZVPPD on ZnH⁺ and ZnH₂. ZnH₂ also has Cartesian energy and gradient rows using `def2-TZVPPD-Cartesian` (119 AOs versus 101 spherical). The dense solver requires the Cartesian AO count raised to the fourth power to fit a signed 32-bit index. Def2-ECP rows are rejected. CUDA UHF requires uniform STO-3G s/p. KS, ROHF, GHF, and complex spinor HF remain outside this coverage.
- ROHF: SOSCF / level shift throw. GHF: `MP2` / `FCI` / soscf throw.
- Post-HF, continuum solvent, and CPHF response are not `MeanFieldMethod` members. SCF entries are `calc_energy(Frame&)` / `calc_energy(const Frame&)` / `calc_forces(Frame&)`. Beside that: `ADC<RHF>::adc2` / `adc2x` / `ip_adc2` / `cvs_ip_adc2` / `ea_adc2`, `DirectRPA<RHF>::run`, `BSE<RHF>::solve`, `GF2<RHF>::run`, `G0W0<RHF>::run`, `Stability<RHF>::run`, `TDA<RHF>::solve`, `TDHF<RHF>::solve`, `CISD<RHF>::solve`, `CCSD<RHF>::eom_ee_ccsd` / `eom_ip_ccsd` / `eom_ea_ccsd`, `CC2<RHF>::eom_cc2`, `CCSD<UHF>::eom_sf_ccsd`, `SfTDA<UHF>::solve`, `SfTDHF<UHF>::solve`, `MP2<Method>::calc_energy`, `WithSolvent<Method>::calc_energy`, `Hessian<RHF|UHF|ROHF>::run`, `Polarizability<RHF>::run`.

## 2. Periodic Hartree–Fock

| Capability | Public implementation notes |
| --- | --- |
| Γ-point periodic RHF | Truncated lattice; `RHF.periodic`; short-range erfc gate |
| k-point periodic RHF | Both standalone methods accept a trailing `sigma_ha = 0`. Positive widths use a common chemical potential and check free energy and occupations. See [`scf/periodic-hf/krhf-fermi.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/periodic-hf/krhf-fermi.cpp) for the PySCF 2.15.1 comparison. Standalone CUDA builds grids and matrices on the device. The default stages use bounded graph replay at both zero and positive widths and preserve the first accepted density’s totals. Positive widths require the default stages and criterion. Nested CUDA requires integer filling. `cpu::scf::KRHF` : `cpu::Driver<scf::Phase>` + `cpu::HF` and `cuda::scf::KRHF` : `cuda::Driver<scf::Phase>` + `cuda::DriverNode` + `cuda::HF` (not `MeanFieldMethod`). Stages fock, mix, diagonalize, density, check; mix is the identity (no DIIS). Absolute energy change is a Criterion on `ConvergenceMetrics`; `Driver::converged()` is the verdict. The method does not assign convergence. `KRHF{basis, charge = 0, tol = 1e-9, max_iter = 40, sigma_ha = 0}` with `set_k_points(MonkhorstPack)` (default Γ; `time_reversal` must be false) : `calc_energy(Frame&)` / `calc_energy(const Frame&)`. Orthorhombic cell, s functions, Monkhorst–Pack mesh, FFT Coulomb/exchange with Ewald exchange divergence. `calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV]; `calc_energy(const Frame&)` writes nothing; `energy()` [Ha]; `iterations()`. CPU `requires_full_frame()` is true. Nested `on(phase).add` accumulates energy. Device step is Coulomb, exchange, Fock, diagonalization, occupation, density. l > 0 throws (`krhf_ao_lgt0`). `provides_force()` is false; `calc_forces(Frame&)` throws (`krhf_nuclear_forces`). Tutorial: [k-point HF](../tutorial/methods/scf-periodic-hf.md#periodic-kpoint-hf) |
| k-point UHF periodic HF | `cpu::scf::KUHF` : `cpu::Driver<scf::Phase>` + `cpu::HF` (not `MeanFieldMethod`). Stages fock, mix, diagonalize, density, check; mix is the identity (no DIIS). Absolute energy change is a Criterion on `ConvergenceMetrics`; `Driver::converged()` is the verdict. The method does not assign convergence. `KUHF{basis, n_alpha, n_beta, charge = 0, tol = 1e-9, max_iter = 40}` with `set_k_points(MonkhorstPack)` as in KRHF : `calc_energy(Frame&)` / `calc_energy(const Frame&)`. Same orthorhombic s-function FFTDF envelope as KRHF. `n_alpha` / `n_beta` are mesh totals (`KUHF.nelec`; spin is not scaled by the number of k-points). Fock is `J = Ja+Jb`, `vhf = J-K` per spin (`KUHF.get_veff`); occupation fill is 1 (`get_occ`). `calc_energy(Frame&)` overwrites `kEnergy` and `kEnergyElectronic` [eV]; `calc_energy(const Frame&)` writes nothing; `energy()` [Ha]; `iterations()`. CPU `requires_full_frame()` is true. Nested `on(phase).add` accumulates energy. l > 0 throws (`krhf_ao_lgt0`). `provides_force()` is false; `calc_forces(Frame&)` throws (`kuhf_nuclear_forces`). Both Frame fields hold the total contribution. The archive in [`scf/periodic-hf`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/periodic-hf) covers triplets along a and c and a closed-shell control. Standalone `cuda::scf::KUHF` accepts the same constructor and Frame overloads. It exposes `electronic_energy()` [Ha] and `occupations()` in spin, k, band order. CUDA uses static host assembly and FP64 graph replay with device convergence. Nested accumulation is CPU only. |

PW/GPW product paths are semi-local DFT — see [DFT § Periodic](dft.md#4-periodic-kohnsham).

## 3. SCF infrastructure

| Capability | Public implementation notes |
| --- | --- |
| DIIS | Device CDIIS |
| Linear damping |  |
| Level shift (Saunders–Hillier) |  |
| SOSCF |  |
| Canonical orthogonalization |  |
| Hcore / MINAO guess | CPU MINAO uses occupied ANO-RCC columns for H through Cl on Cartesian all-electron packs. CUDA supports H through F auxiliary data and separately requires an STO-3G target (H through O). Unsupported packs select Hcore. CPU UHF defaults to Hcore. The projected trace can differ from the molecular electron count. |
| ASPC density predictor | AIMD warm start |
| ⟨S²⟩ analysis |  |
| Spherical (pure) AO | CPU and CUDA RHF use `CartToSph` through g. CUDA normalizes columns in the device overlap metric and transforms each ERI shell block before storage. |
| RI-J / RI-JK | def2-universal JKFIT; SCF only |
| CFMM-J | `Coulomb::CFMM` |
| Native Rys ERI (l ≤ 4) | CPU s/p/d/f/g values and first derivatives. ZnH⁺ and ZnH₂ with def2-TZVPPD exercised through RHF energy and forces against PySCF 2.15.1. |
| Device ERI | Uniform STO-3G s/p uses `launch_eri_sp`. Ragged shells use McMurchie–Davidson tiles through g and Boys orders through 17 for derivatives. |
| ECP | Semi-numerical forces |
| x2c-1e | `cpu::scf::RHF::calc_forces(Frame&)` with `set_x2c(true)` returns `GradientResult` and writes `kAtom_fx/fy/fz` [eV/Å] and `kEnergy` [eV] (`energy()` stays [Ha]). Molecular RHF: H2/STO-3G, H2O/6-31G, HCl/6-31G. An isolated atom is `RHF::calc_energy` only (Ar/def2-TZVP). `Hessian<RHF>::run` and `Hessian<UHF>::run` throw with x2c. No `x2c` on `cuda::scf::RHF`. Tutorial: [basis sets](../tutorial/ch04-basis-sets.md#nuclear-forces) |
| Diagonalization | LAPACK / cuSOLVER |

**Bases:** STO-3G, 6-31G, 6-31G\*, 6-31+G\*, def2-SVP, def2-TZVP, def2-TZVPPD, aug-cc-pVDZ, cc-pVDZ.
STO-3G, the Pople sets and def2-TZVPPD-Cartesian are Cartesian. def2-SVP, def2-TZVP, def2-TZVPPD, aug-cc-pVDZ, and
cc-pVDZ are spherical. cc-pVDZ is tabulated for H and O.
