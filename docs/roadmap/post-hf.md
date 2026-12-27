# Post-Hartree–Fock Correlation

Tutorial: [Electron correlation](../tutorial/ch07-correlation.md).

Correlation on a converged HF reference. Each method is its own type
(`MP2{mf}`, `MP3`, `MP4`, `CC2`, `CCSD` with `ccsd_t`, `CASCI`, `CASSCF`,
`FCI`, `SelectedCI`, `NEVPT2`), not a member of `MeanFieldMethod`. CCSD and CC2 amplitude
iterations are `Driver<cc::Phase>`; CASSCF and selected CI use
`Driver<mc::Phase>`; the others are single-shot and throw on a
non-converged reference. Legend: [Roadmap index](index.md).

## 1. Møller–Plesset

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| RMP2 | ✓ | ✓ | Canonical O(N⁵). Python `scf.MP2(rhf).run(frame)` runs fresh RHF and correlation on the backend of the supplied `RHF` or `CudaRHF`. `scf.CudaMP2` requires `CudaRHF`. Both match PySCF within 1e-6 Ha for all five [benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/scf/bench_rmp2.py) energies on water and the eight-water chain in STO-3G. `cuda::scf::MP2{cuda_rhf}.run(Frame&)` consumes device RHF orbitals/ERIs for energy; occupied tiling, cuBLAS contractions and CUB spin-channel reduction. Dense reference limit 215 AOs; timed by `benchmarks/perf/scf/mp2.cu` |
| UMP2 | ✓ | ✓ | All-electron energy via `MP2<UHF>{uhf}.run(frame, &guess)` and `cuda::scf::MP2{cuda_uhf}.run(frame, &guess)`. UHF, same-spin, opposite-spin, correlation and total energies match tight PySCF 2.15.1 pins for O₂, OH and H₂O⁺ in Cartesian STO-3G (FP64, 1e-9 relative, 1e-12 Ha for zero). See `regressions/scf/mp2/REFERENCE.md`. CUDA contracts device orbitals and integrals on the GPU. UHF still polls convergence on the host. |
| ROMP2 | ✓ | ○ | UMP2 on ROHF reference |
| Frozen-core MP2 | ✓ | ✓ | `MP2::frozen = N`; CUDA canonical RHF energy, pinned by frozen-core water / 6-31G*. CPU RI-MP2 combination reachable |
| RI-MP2 | ✓ | ○ | Closed-shell RHF with RI-J or RI-JK, def2-universal-jkfit and optional frozen core. Five energies pinned to PySCF DFRMP2. [evidence](../../regressions/scf/ri-mp2) |
| SCS-MP2 / SOS-MP2 | ✓ | ✓ | `MP2::os_scale` / `ss_scale`; CUDA canonical RHF energy, SCS water external pins and spin-channel kernel checks |
| RMP2 / UMP2 analytic gradient | ✓ | ○ | Lagrangian + Z-vector |
| ROMP2 gradient | ○ | ○ | |
| MP2 Hessian | ○ | ○ | |
| RMP3 | ✓ | ○ | Closed-shell. The [scientific benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/scf/bench_rmp3.py) compares the public CPU entry `scf.MP3(rhf).run(frame)` against PySCF RHF and NumPy spatial MP3 diagrams on single and eight-water STO-3G systems. |
| RMP4(SDTQ) | ✓ | ○ | Closed-shell |
| Local / DLPNO / F12 MP2 | ○ | ○ | |

## 2. Configuration interaction

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| FCI (determinant-driven) | ✓ | ✓ | `FCI<RHF>{mf}.run(frame)` in `cpu::scf` and `cuda::scf` uses all orbitals and electrons up to 14 spatial orbitals and 2,000 determinants. PySCF checks in `regressions/scf/multireference/REFERENCE.md` cover He, H₂, H₂O and H₂O²⁺ in Cartesian STO-3G. CPU Python `scf.FCI(rhf).run(frame)` is checked by `fci.sto3g.energy` within 1e-8 Ha. |
| Variational selected CI | ◐ | ◐ | C++ `SelectedCI{rhf}.run(frame)` and CPU Python [`SelectedCI(rhf).run(frame)`](../tutorial/methods/scf-multireference.md#selected-ci) compute one real closed-shell ground state with up to 56 orbitals. [PySCF 2.15.1 pins](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/scf/selected-ci/REFERENCE.md) cover H₂, H₆ and H₈. CUDA 12.4+ conditional graphs support up to 32 Davidson columns in C++. No perturbative correction. |
| Heat-bath CI | ○ | ○ | |

CIS excitation energies live under
[Excited States](excited-states.md) (`TDA<RHF>::run`), not here.

## 3. Coupled cluster

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| CC2 | ✓ | ○ | `cpu::scf::CC2<Method>` : `cpu::Driver<cc::Phase>` (not `MeanFieldMethod`, no `HF` tag). Stages `update → mix → energy → check`, mounted with `on(phase).add` in the constructor. Doubles residual is PySCF `rccsd.update_amps` when `cc.cc2` (full singles, T₂ at most linear in T₂). max\|Δt\| is published on `ConvergenceMetrics::residual`; `AmplitudeConverged` decides; the method does not assign convergence. `CC2{mf, diis = true, tol = 1e-10, max_iter = 100}` — const after construction. The reference is not owned. `run(Frame&)` drives the reference SCF, overwrites `kEnergy` with the correlated total [eV], and returns `CC2Result` [Hartree]. `run(const Frame&)` writes nothing. There is no `forces(Frame&)`. `provides_energy()` and `requires_full_frame()` are true; `provides_force()` is false. Nested `on(phase).add` accumulates `kEnergy` and refuses a force request. Closed-shell RHF only. No CUDA path. `eom_cc2` stays a method of this object. Pinned in `scf/coupled-cluster`: H₂/STO-3G (T₁ = 0, CC2 = MP2) and H₂O/STO-3G (T₁ nonzero, distinct from MP2). Tutorial: [H₂](../tutorial/methods/scf-coupled-cluster.md#cc2-h2-sto3g), [H₂O](../tutorial/methods/scf-coupled-cluster.md#cc2-h2o-sto3g) |
| CCSD | ✓ | ◐ | `cpu::scf::CCSD<Method>` : `cpu::Driver<cc::Phase>` (not `MeanFieldMethod`, no `HF` tag). Stages `update → mix → energy → check`, mounted with `on(phase).add` in the constructor. max\|Δt\| is published on `ConvergenceMetrics::residual`; `AmplitudeConverged` decides; the method does not assign convergence. `CCSD{mf, diis = true, frozen = 0, tol = 1e-10, max_iter = 100}` — const after construction. The reference is not owned. `run(Frame&)` drives the reference SCF, overwrites `kEnergy` with the correlated total [eV], and returns `CCSDResult` [Hartree]. `run(const Frame&)` writes nothing. `forces(Frame&)` overwrites `kAtom_f*` [eV/Å] and `kEnergy` [eV] and returns `GradientResult`. `ccsd_t(Frame&)` returns `CCSDTResult` [Hartree]. `provides_energy()`, `provides_force()`, and `requires_full_frame()` are true. Nested `on(phase).add` accumulates `kEnergy`, and `kAtom_f*` when the parent requests forces. Closed-shell RHF only. `frozen != 0` throws on `forces`. The standalone `scf/coupled-cluster/ccsd-cuda.cpp` case checks CPU and CUDA Jacobi and DIIS energies against PySCF 2.15.1 for H₂ and H₂O in STO-3G, plus the He zero-virtual limit. CUDA coverage is standalone `cuda::scf::CCSD{mf}.run(frame)` energy with an unshifted, all-electron RHF reference and CUDA 12.4+ conditional graphs. Tutorial: [coupled cluster](../tutorial/methods/scf-coupled-cluster.md#call) `cpu::scf::CCSD<Method>` : `cpu::Driver<cc::Phase>` (not `MeanFieldMethod`, no `HF` tag). Stages `update → mix → energy → check`, mounted with `on(phase).add` in the constructor. max\|Δt\| is published on `ConvergenceMetrics::residual`; `AmplitudeConverged` decides; the method does not assign convergence. `CCSD{mf, diis = true, frozen = 0, tol = 1e-10, max_iter = 100}` — const after construction. The reference is not owned. `run(Frame&)` drives the reference SCF, overwrites `kEnergy` with the correlated total [eV], and returns `CCSDResult` [Hartree]. `run(const Frame&)` writes nothing. `forces(Frame&)` overwrites `kAtom_f*` [eV/Å] and `kEnergy` [eV] and returns `GradientResult`. `ccsd_t(Frame&)` returns `CCSDTResult` [Hartree]. `provides_energy()`, `provides_force()`, and `requires_full_frame()` are true. Nested `on(phase).add` accumulates `kEnergy`, and `kAtom_f*` when the parent requests forces. Closed-shell RHF only. `frozen != 0` throws on `forces`. The standalone `scf/coupled-cluster/ccsd-cuda.cpp` case checks CPU and CUDA Jacobi and DIIS energies against PySCF 2.15.1 for H₂ and H₂O in STO-3G, plus the He zero-virtual limit. CUDA coverage is standalone `cuda::scf::CCSD{mf}.run(frame)` energy with an unshifted, all-electron RHF reference and CUDA 12.4+ conditional graphs. Tutorial: [coupled cluster](../tutorial/methods/scf-coupled-cluster.md#call). Python CPU exposes all-electron energy with Jacobi or DIIS (see ). [evidence](../../regressions/scf/coupled-cluster) `cpu::scf::CCSD<Method>` : `cpu::Driver<cc::Phase>` (not `MeanFieldMethod`, no `HF` tag). Stages `update → mix → energy → check`, mounted with `on(phase).add` in the constructor. max\|Δt\| is published on `ConvergenceMetrics::residual`; `AmplitudeConverged` decides; the method does not assign convergence. `CCSD{mf, diis = true, frozen = 0, tol = 1e-10, max_iter = 100}` — const after construction. The reference is not owned. `run(Frame&)` drives the reference SCF, overwrites `kEnergy` with the correlated total [eV], and returns `CCSDResult` [Hartree]. `run(const Frame&)` writes nothing. `forces(Frame&)` overwrites `kAtom_f*` [eV/Å] and `kEnergy` [eV] and returns `GradientResult`. `ccsd_t(Frame&)` returns `CCSDTResult` [Hartree]. `provides_energy()`, `provides_force()`, and `requires_full_frame()` are true. Nested `on(phase).add` accumulates `kEnergy`, and `kAtom_f*` when the parent requests forces. Closed-shell RHF only. `frozen != 0` throws on `forces`. The standalone `scf/coupled-cluster/ccsd-cuda.cpp` case checks CPU and CUDA Jacobi and DIIS energies against PySCF 2.15.1 for H₂ and H₂O in STO-3G, plus the He zero-virtual limit. CUDA coverage is standalone `cuda::scf::CCSD{mf}.run(frame)` energy with an unshifted, all-electron RHF reference and CUDA 12.4+ conditional graphs. Tutorial: [coupled cluster](../tutorial/methods/scf-coupled-cluster.md#call). Python CPU `scf.CCSD(rhf).run(frame)` exposes all-electron energy with Jacobi or DIIS. [evidence](../../regressions/scf/coupled-cluster/ccsd-python.py) |
| CCSD(T) | ✓ | ○ | Non-iterative triples |
| CCSD nuclear gradient | ✓ | ○ | FD of CCSD energy (not Lagrangian/Z-vector yet) |
| CCSD(T) gradient / CCSD Hessian | ○ | ○ | |
| Open-shell / DF / F12 / local CC | ○ | ○ | |

## 4. Multireference

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| CASCI | ✓ | ○ | Dense FCI in active space |
| CASSCF | ✓ | ○ | `cpu::scf::CASSCF<Method>` : `cpu::Driver<mc::Phase>` (not `MeanFieldMethod`, no `HF` tag). Stages `rotate → casci → gradient → check`, mounted with `on(phase).add` in the constructor. max \|g\| is published on `ConvergenceMetrics::residual`; `OrbitalGradientConverged` decides; the method does not assign convergence. `CASSCF{mf, ncas, nelecas}` — `orb_tol` defaults to `max(mf.tol, 1e-8)` [Hartree], `max_macro = 50`. Explicit overload `CASSCF{mf, ncas, nelecas, orb_tol, max_macro}`. `ncas`, `nelecas`, `orb_tol`, and `max_macro` are const after construction. The reference is not owned. `run(Frame&)` drives the reference SCF, overwrites `kEnergy` with the correlated total [eV], and returns `CASSCFResult` [Hartree] (`e_casscf`, `e_corr`, `ncas`, `nelecas`, `ncore`, `iterations`, `converged`). `run(const Frame&)` writes nothing. There is no `forces(Frame&)`. `provides_energy()` and `requires_full_frame()` are true; `provides_force()` is false. Nested `on(phase).add` accumulates `kEnergy` and refuses a force request. Closed-shell RHF only. No CUDA path. Pinned in `scf/multireference`: H₂/STO-3G CAS(2,2) (ncore = nvirt = 0, one CI pass) and H₂O/STO-3G CAS(2,2) (ncore = 4, nvirt = 1, orbital step). Tutorial: [multireference](../tutorial/methods/scf-multireference.md#call) |
| SC-NEVPT2 | ✓ | ○ | On closed-shell CASSCF |
| State-averaged CAS / RAS / GAS / DMRG | ○ | ○ | |
| CASPT2 / PC-NEVPT2 / QD-NEVPT2 | ○ | ○ | |
| CASSCF analytic gradient | ○ | ○ | |
