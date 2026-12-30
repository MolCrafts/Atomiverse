# Excited States and Many-Body Methods

Tutorial: [Electronic excitations](../tutorial/electronic-excitations.md).

Response and many-body methods on HF/KS references. Legend:
[Roadmap index](index.md).

## 1. SCF and linear response

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| ΔSCF / MOM / IMOM | ✓ | ✓ | `UHF::delta_scf` with frozen (IMOM) or updated (MOM) occupied orbitals. Both backends match PySCF 2.15.1 for N₂ and water in STO-3G. |
| CIS / TDA (RHF) | ✓ | ◐ | CUDA supports dense Cartesian spaces up to 512 orbital pairs. `TDA<RHF>::solve` after `RHF::calc_energy`. Singlet and triplet energies, transition dipoles and strengths verified for Cartesian CH₂O/6-31G* and CH₄/STO-3G against PySCF 2.15.1 in double, mixed and single modes with FP64 electronic arithmetic. The [`scf/tddft/cis`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cis) replay checks complete methane multiplets and exact triplet darkness [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cis/cis.py) CPU Python exposes both channels through `TDA(rhf).solve(n_states, channel)`. CPU restarted Davidson matches PySCF 2.15.1 for the eight lowest singlets and triplets on 8- and 16-water chains in Cartesian STO-3G. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cis/chains.jsonl) |
| Spin-conserving CIS / TDA (UHF) | ✓ | ✓ | `TDA<UHF>::solve` after `UHF::calc_energy`. PySCF 2.15.1, Cartesian STO-3G, triplet O₂ and doublet H₂O⁺, all 30 and 22 roots. Dense limit 512 singles across both spins. CPU Python `UHFTDA(mf).solve(n_states)` also matches PySCF 2.15.1 on all 511 roots of H32⁺. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/uhf-tda-h32.json) |
| TDHF / RPA (RHF) | ✓ | ◐ | `TDHF<RHF>::solve` after `RHF::calc_energy`. CUDA supports Cartesian RHF up to 215 basis functions, with dense response storage. Both spin channels match PySCF 2.15.1 for CH₂O (eight roots, 6-31G*), CH₄ (20 roots, STO-3G) and a water trimer (first root, 6-31G*) in double, mixed and single modes with FP64 electronic arithmetic. Debug logs include metric and residual norms. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/tdhf) Python exposes both channels through `TDHF(rhf).solve(n_states, channel)`. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/tdhf/tdhf.py) CPU Davidson retains coupled Ritz amplitudes on restart for the 20- and 24-water singlet cases. |
| CIS(D) | ✓ | ○ | `CISD<RHF>::solve` after `RHF::calc_energy`. Not an `RHF` member |
| TDA-TDDFT (RKS) | ✓ | ○ | Restricted TDA singlets and triplets with LDA, GGA, global hybrids and CAM-B3LYP. RKSTDA reproduces PySCF roots for both channels. [LSDA and B3LYP](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/rks-tda.jsonl) [evidence](../../python/tests/test_rks_tda.py) |
| TDA-TDDFT (UKS) | ✓ | ○ | `TDA<UKS>::solve` (`pyscf.tdscf.uks.TDA`). Spin-conserving LSDA through Python `UKSTDA(mf).solve(n_states)` against PySCF 2.15.1 (O₂ and H₂O⁺). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft) |
| Full LR-TDDFT (RKS) | ✓ | ○ | `TDDFT<RKS>::solve` (`pyscf.tdscf.rks.TDDFT`). Casida A/B, singlet + triplet; range-separated hybrids throw a ValueError in Python. `TDDFT(mf).run` reproduces PySCF PBE and B3LYP spectra. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/rks-tddft.jsonl) |
| Full LR-TDDFT (UKS) | ✓ | ○ | `TDDFT<UKS>::solve` (`pyscf.tdscf.uks.TDDFT`). Pure LSDA via Python `TDDFT(mf).run`. The PySCF pin uses `tdscf.TDDFT`, which selects `CasidaTDDFT` for LSDA. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/uks-tddft.jsonl) The historical `run` example is obsolete. Use `atv.scf.TDDFT(mf).solve(3)` on a converged LSDA reference for the three lowest roots and length-gauge strengths (PySCF 2.15.1). [evidence](../../python/tests/test_uks_tddft_forces.py) |
| Spin-flip TDA / TDDFT | ✓ | ○ | `SfTDA<UHF>::solve` / `SfTDHF<UHF>::solve` [evidence](../../python/tests/test_sf_td.py) [evidence](../../python/tests/test_sf_response.py) [evidence](../../tests/cpu/scf/internal/test_spin_flip_response.cpp) |
| Spin-resolved TDA, TDHF and TDDFT amplitudes | ✓ | ○ | Normalized X and Y for restricted singlets and triplets and unrestricted spin-conserving response. Cartesian STO-3G water, water cation, Be and Li against PySCF 2.15.1. [evidence](../../python/tests/test_td_amplitudes.py) |
| CIS/TDA analytic forces | ✓ | ○ | `TDA<RHF>::calc_forces`, analytic by default with optional central differences: total forces on isolated RHF singlets. First two roots of Cartesian water/STO-3G and formaldehyde/6-31G* against PySCF 2.15.1 within 1e-5 Ha/Bohr per component. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cis-grad) |
| UKS LSDA TDDFT total forces | ✓ | ○ | [evidence](../../python/tests/test_uks_tddft_forces.py) |
| TDA NAC vectors | ✓ | ○ | RHF singlet vectors and norms through `TDA<RHF>::nac_vectors` and Python `TDA.nac_vectors` / `TDA.nac_strength`. No FSSH uses them. PySCF 2.15.1 spin determinant overlaps for water and formaldehyde. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/tda-nac) |
| Real-time TDHF (RHF) | ◐ | ◐ | `RTTDHF::run(frame)` with fixed nuclei and an electric impulse. Frozen and self-consistent evolution. CUDA requires conditional graphs, unshifted molecular RHF through g and a dense ERI tensor with at most 215 Cartesian orbitals. H₂ and water STO-3G pins in [`scf/rt-td`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rt-td). |
| Real-time TDHF (UHF) | ✓ | ○ | [evidence](../../python/tests/test_rt_td_uhf.py) |
| Real-time TDDFT | ○ | ○ | |
| CVS TDDFT | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cvs-rew) LSDA UKS selects the lowest occupied orbitals per spin. [evidence](../../python/tests/test_uks_core_window.py) |
| REW TDDFT | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft/cvs-rew) LSDA UKS retains coupled pairs by inclusive gap in eV, including single-spin windows. [evidence](../../python/tests/test_uks_core_window.py) |

## 2. ADC

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| ADC(2) | ✓ | ○ | `ADC<RHF>::adc2` after `RHF::calc_energy` and Python `ADC(rhf).adc2(n_states=1)` after `rhf.calc_energy(frame)`. Three formaldehyde singlet roots in Cartesian STO-3G checked against PySCF 2.15.1. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/ee_adc2.py) |
| ADC(2)-x | ✓ | ○ | `ADC<RHF>::adc2x` and Python `ADC(rhf).adc2x(n_states=1)` after `rhf.calc_energy(frame)`. Three formaldehyde singlet roots in Cartesian STO-3G checked against PySCF 2.15.1. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/ee_adc2.py) |
| IP-ADC(2) | ✓ | ✓ | Closed-shell RHF, Cartesian STO-3G. The five lowest ionizations of water and formaldehyde match PySCF 2.15.1. Use `ADC<RHF>::ip_adc2(count)` or `cuda::scf::ADC::ip_adc2(frame, count)`. After `rhf.calc_energy(frame)`, Python exposes `ADC(rhf).ip_adc2(n_states)` on CPU. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/ip_adc2.py) |
| IP-ADC(2) ionized-state one-particle densities | ✓ | ○ | [evidence](../../python/tests/test_ip_adc_density.py) [evidence](../../tests/cpu/scf/internal/test_ip_adc.cpp) |
| CVS-IP-ADC(2) | ✓ | ✓ | `cvs_ip_adc2` selects the lowest occupied orbitals and retains all-electron MP2. PySCF pins in [`scf/adc/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/REFERENCE.md) cover one core in water and formaldehyde and all 114 roots for two formaldehyde cores. CUDA supports up to 16 roots when the IP space exceeds 215 configurations. After `rhf.calc_energy(frame)`, Python exposes `ADC(rhf).cvs_ip_adc2(n_core, n_states)` on CPU. [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc/ip_adc2.py) |
| CVS-IP-ADC(2)-x | ✓ | ○ | [evidence](../../python/tests/test_hf_bindings.py) |
| Unrestricted IP-ADC(3) on UHF | ✓ | ○ | After direct UHF, `ADC<UHF>::ip_adc3` and `atv.scf.UADC(mf).ip_adc3(n_states)` give signed all-electron roots and removal spins. OH and H₂O⁺ in STO-3G agree with PySCF 2.15.1 within 1e-5 eV. [evidence](../../python/tests/test_uadc_ip.py) |
| Unrestricted CVS-IP-ADC(2) | ✓ | ○ | [evidence](../../python/tests/test_uadc.py) |
| EA-ADC(2) | ✓ | ○ | `ADC<RHF>::ea_adc2` and Python `ADC(rhf).ea_adc2(n_states)`: signed energies and spin-summed pole strengths. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/adc) |
| EA-ADC(3) | ✓ | ○ | Signed attachment energies and pole strengths against PySCF 2.15.1. [evidence](../../tests/cpu/scf/internal/test_ea_adc3.cpp) |
| ADC(3) / other CVS channels / ADC gradient | ○ | ○ | |
| Unrestricted ADC(3) neutral excitations | ✓ | ○ | [evidence](../../python/tests/test_uadc3.py) |

## 3. EOM coupled cluster

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| EOM-EE-CCSD | ✓ | ○ | `CCSD<RHF>::eom_ee_ccsd` (singlet). Not an `RHF` member · Restricted spatial singlets in C++ and Python with right residuals. [evidence](../../python/tests/test_eom_ee_ccsd.py) |
| EOM-IP / EA-CCSD | ✓ | ○ | `CCSD<RHF>::eom_ip_ccsd` / `eom_ea_ccsd`, also in Python, return spatial roots and right residuals. [evidence](../../python/tests/test_charged_eom.py) |
| Unrestricted EOM-EA-CCSD | ✓ | ○ | Signed vertical attachment to a molecular UHF parent with exact integrals and both spin projections. [evidence](../../python/tests/test_ueom_ea_ccsd.py) |
| CVS-EOM-IP-CCSD | ✓ | ○ | Restricted core-hole ionization with all-electron CCSD amplitudes. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/eom-cc/cvs-ip) |
| Unrestricted EOM-IP-CCSD | ✓ | ○ | [evidence](../../python/tests/test_ueom_ip.py) |
| EOM-SF-CCSD | ✓ | ○ | `CCSD<UHF>::eom_sf_ccsd` |
| EOM-CC2 | ✓ | ○ | `CC2<RHF>::eom_cc2` |
| EOM-DIP / DEA / other CVS channels / STEOM / gradients | ○ | ○ |  |

## 4. Simplified / tight-binding response

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| TD-DFTB | ✓ | ○ | DFTB2.td_casida on closed-shell Γ mio. H₄ and H₂O singlet and triplet energies pinned to DFTB+ 26.1 within 1e-4 eV. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/td-dftb) Beyond Γ, CPU mio singlets and triplets on insulating C₂ and C₄ meshes agree within 1e-4 eV with weighted Niehaus response from DFTB+ 26.1 orbitals and charge probes. Mesh optics remain open. [evidence](../../python/tests/test_td_dftb2_kmesh.py) DFTB3.td_casida covers neutral closed-shell 3ob cluster singlets. Water and formaldehyde match the projected full charge response of DFTB+ 26.1 orbitals and frozen shifts within 1e-4 eV. [evidence](../../python/tests/test_td_dftb3.py) |
| TD-DFTB excited gradient / NAC | ○ | ○ | |
| sTDA / sTDDFT / sTDA-xTB | ◐ | ○ | sTDA-xTB isolated neutral closed-shell H/C/N/O singlets only. sTDA and sTDDFT remain open. [evidence](../../python/tests/test_stda_xtb.py) |

## 5. Green’s function and many-body

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| G0W0 (spectral) | ✓ | ○ | `G0W0<RHF>::run` (`pyscf.gw.gw_exact.GWExact`). Not an `RHF` member. Periodic GPW is `GpwDft::g0w0` and molecular Python uses `scf.G0W0(rhf).run()` after `rhf.calc_energy(frame)`. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/green-function) With `linearized=True`, all orbital energies and Z factors for H₂ and water/STO-3G agree with PySCF 2.15.1. [evidence](../../python/tests/test_hf_bindings.py) |
| G0W0 (contour deformation) | ✓ | ○ | Nonlinear `G0W0(rhf).solve_cd(orbitals)` with all orbitals and spherical def2-universal-jkfit screening on unfitted RHF. Water/STO-3G against PySCF 2.15.1 GWCD. [evidence](../../python/tests/test_hf_bindings.py) |
| Direct RPA | ✓ | ✓ | `DirectRPA<RHF>::run` after standalone closed-shell RHF. Dense all-electron correlation and total energies, trace and complete singlet spectrum verified for Cartesian H₂ and water/STO-3G against PySCF 2.15.1 and between backends in FP64. CPU Python exposes `DirectRPA(rhf).run()`. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/green-function) |
| BSE@G0W0 | ✓ | ○ | `BSE<RHF>::solve` RHF singlet energies, transition dipoles and oscillator strengths. Full and TDA roots pinned to PySCF 2.15.1 on water. [evidence](../../python/tests/test_rhf_bse.py) |
| Spin-conserving BSE@G0W0 (UHF) | ✓ | ○ | UHF with spectral G0W0 and static screening. Full and TDA roots pinned to PySCF 2.15.1 for H₆⁺ and H₈⁺. [evidence](../../python/tests/test_ubse.py) |
| One-shot GF2 | ✓ | ○ | `GF2<RHF>::run` [evidence](../../python/tests/test_hf_bindings.py) was renamed to `GF2<RHF>::solve()`. Python uses `atv.scf.GF2(rhf).solve()`. |
| Self-consistent GW / RPAX / SOSEX | ○ | ○ | |

Periodic MP2 / RPA / GW depth is tabulated under
[DFT § Periodic](dft.md#4-periodic-kohnsham).
