# Method catalog

One page per method; one `##` section per variant. Each page states what the method is, the
public API that runs it, its reference numbers and where they come from, and
timings where they were measured. These are reference pages,
not a reading order — the [tutorial index](../index.md) gives the reading order;
what is implemented on which backend is the [roadmap](../../roadmap/index.md).

Page policy and template: [methods/README](README.md).

## Gaussian-basis electronic structure

Hartree–Fock, Kohn–Sham, post-HF, excited states, molecular properties and environments. Oracle: **PySCF**.

| Page | Page sections |
| ---- | -------- |
| [Unrestricted Hartree–Fock (UHF)](scf-uhf.md) | [`delta-scf-n2`](scf-uhf.md#delta-scf-n2) |
| [Restricted open-shell Hartree–Fock (ROHF)](scf-rohf.md) | [`rohf-hessian-o2`](scf-rohf.md#rohf-hessian-o2) |
| [Generalized Hartree–Fock (GHF)](scf-ghf.md) | [`ghf-grad-h3-sto3g`](scf-ghf.md#ghf-grad-h3-sto3g) |
| [Restricted Kohn–Sham DFT (RKS)](scf-rks.md) | [`blyp-water-sto3g`](scf-rks.md#blyp-water-sto3g), [`b2plyp-h2o`](scf-rks.md#b2plyp-h2o), [`rks-hessian-h2o-sto3g`](scf-rks.md#rks-hessian-h2o-sto3g) |
| [Unrestricted Kohn–Sham DFT (UKS)](scf-uks.md) | [`uks-hessian-o2-sto3g`](scf-uks.md#uks-hessian-o2-sto3g) |
| [Restricted open-shell Kohn–Sham DFT (ROKS)](scf-roks.md) | [`roks-o2-sto3g`](scf-roks.md#roks-o2-sto3g), [`roks-grad-o2-sto3g`](scf-roks.md#roks-grad-o2-sto3g) |
| [Molecular SCF properties](scf-properties.md) | [`wannier-centers`](scf-properties.md#wannier-centers), [`static-polariz-h2o`](scf-properties.md#static-polariz-h2o) |
| [Møller–Plesset perturbation theory (MP2, MP3, MP4)](scf-mp2.md) | [`frozen-core-mp2-h2o`](scf-mp2.md#frozen-core-mp2-h2o), [`scs-mp2-h2o-sto3g`](scf-mp2.md#scs-mp2-h2o-sto3g), [`ump2-o2-sto3g`](scf-mp2.md#ump2-o2-sto3g), [`ump2-grad-o2-sto3g`](scf-mp2.md#ump2-grad-o2-sto3g), [`romp2-o2-sto3g`](scf-mp2.md#romp2-o2-sto3g), [`mp3-h2-sto3g`](scf-mp2.md#mp3-h2-sto3g), [`mp4-h2-sto3g`](scf-mp2.md#mp4-h2-sto3g), [`cuda-closed-shell-mp2`](scf-mp2.md#cuda-closed-shell-mp2), [`cuda-open-shell-mp2`](scf-mp2.md#cuda-open-shell-mp2) |
| [Coupled cluster (CCSD, CCSD(T), CC2)](scf-coupled-cluster.md) | [`ccsd-h2-sto3g`](scf-coupled-cluster.md#ccsd-h2-sto3g), [`ccsd-grad-h2o-sto3g`](scf-coupled-cluster.md#ccsd-grad-h2o-sto3g), [`ccsd-t-h2o-sto3g`](scf-coupled-cluster.md#ccsd-t-h2o-sto3g), [`cc2-h2-sto3g`](scf-coupled-cluster.md#cc2-h2-sto3g), [`cc2-h2o-sto3g`](scf-coupled-cluster.md#cc2-h2o-sto3g) |
| [Equation-of-motion coupled cluster (EOM-CC)](scf-eom-cc.md) | [`eom-ee-ccsd`](scf-eom-cc.md#eom-ee-ccsd), [`eom-ip-ccsd`](scf-eom-cc.md#eom-ip-ccsd), [`eom-ea-ccsd`](scf-eom-cc.md#eom-ea-ccsd), [`eom-sf-ccsd-o2`](scf-eom-cc.md#eom-sf-ccsd-o2), [`eom-cc2-h2`](scf-eom-cc.md#eom-cc2-h2) |
| [Algebraic diagrammatic construction (ADC)](scf-adc.md) | [`adc2-h2co-sto3g`](scf-adc.md#adc2-h2co-sto3g), [`adc2x-h2co-sto3g`](scf-adc.md#adc2x-h2co-sto3g), [`ip-adc2-h2o-sto3g`](scf-adc.md#ip-adc2-h2o-sto3g), [`ea-adc2-h2-sto3g`](scf-adc.md#ea-adc2-h2-sto3g) |
| [Configuration interaction and multireference methods](scf-multireference.md) | [`cisd-h2co-sto3g`](scf-multireference.md#cisd-h2co-sto3g), [`casscf-h2-sto3g`](scf-multireference.md#casscf-h2-sto3g), [`casscf-h2o-sto3g`](scf-multireference.md#casscf-h2o-sto3g), [`nevpt2-h2-sto3g`](scf-multireference.md#nevpt2-h2-sto3g), [`casci-h2-sto3g`](scf-multireference.md#casci-h2-sto3g), [`selected-ci`](scf-multireference.md#selected-ci) |
| [Linear-response TDDFT and spin-flip response](scf-tddft.md) | [`h2-b3lyp-hybrid-tda`](scf-tddft.md#h2-b3lyp-hybrid-tda), [`h2-b3lyp-rpa-tddft`](scf-tddft.md#h2-b3lyp-rpa-tddft), [`full-lr-tddft-h2-pbe`](scf-tddft.md#full-lr-tddft-h2-pbe), [`uks-full-lr-o2-lsda`](scf-tddft.md#uks-full-lr-o2-lsda), [`sf-tddft-o2`](scf-tddft.md#sf-tddft-o2), [`spin-flip-tda-o2`](scf-tddft.md#spin-flip-tda-o2) |
| [Green's-function and RPA methods](scf-green-function.md) | [`g0w0-h2-sto3g`](scf-green-function.md#g0w0-h2-sto3g), [`bse-h2-sto3g`](scf-green-function.md#bse-h2-sto3g), [`direct-rpa-h2-sto3g`](scf-green-function.md#direct-rpa-h2-sto3g), [`gf2-h2-sto3g`](scf-green-function.md#gf2-h2-sto3g) |
| [Polarizable continuum solvation (PCM)](scf-solvation.md) | [`ief-pcm-h2o`](scf-solvation.md#ief-pcm-h2o), [`pcm-grad-h2o`](scf-solvation.md#pcm-grad-h2o) |
| [Molecular DFT dispersion corrections (D3BJ, D4)](scf-dispersion.md) | [`dft-d4-h2o-pbe`](scf-dispersion.md#dft-d4-h2o-pbe) |
| [Periodic Hartree–Fock](scf-periodic-hf.md) | [`periodic-kpoint-hf`](scf-periodic-hf.md#periodic-kpoint-hf) |

## Gaussian and plane waves (GPW)

Periodic and isolated Kohn–Sham DFT on the GPW path, dispersion corrections, OT, DFT+U, periodic correlated methods. Oracle: **CP2K**.

| Page | Page sections |
| ---- | -------- |
| [GPW closed-shell Kohn–Sham DFT](gpw-rks.md) | [`gpw-forces-water`](gpw-rks.md#gpw-forces-water), [`gpw-stress-water`](gpw-rks.md#gpw-stress-water), [`gpw-analytic-stress`](gpw-rks.md#gpw-analytic-stress), [`gpw-water-pbe-mt`](gpw-rks.md#gpw-water-pbe-mt), [`gpw-kpoint-stress`](gpw-rks.md#gpw-kpoint-stress), [`gpw-multigrid-kpoints`](gpw-rks.md#gpw-multigrid-kpoints), [`mpi-gpw-scaling-4rank`](gpw-rks.md#mpi-gpw-scaling-4rank), [`gpw-blyp-water`](gpw-rks.md#gpw-blyp-water), [`gpw-kpoint-forces`](gpw-rks.md#gpw-kpoint-forces), [`gpw-metallic-smearing`](gpw-rks.md#gpw-metallic-smearing), [`gpw-pbesol-si`](gpw-rks.md#gpw-pbesol-si), [`gpw-revpbe-si`](gpw-rks.md#gpw-revpbe-si), [`gpw-rpbe-water`](gpw-rks.md#gpw-rpbe-water) |
| [GPW unrestricted Kohn–Sham (UKS)](gpw-uks.md) | [`gpw-uks-forces`](gpw-uks.md#gpw-uks-forces), [`gpw-uks-stress`](gpw-uks.md#gpw-uks-stress), [`gpw-uks-multigrid`](gpw-uks.md#gpw-uks-multigrid), [`gpw-uks-o2-gamma`](gpw-uks.md#gpw-uks-o2-gamma), [`gpw-uks-pbe`](gpw-uks.md#gpw-uks-pbe), [`gpw-kpoint-uks-forces`](gpw-uks.md#gpw-kpoint-uks-forces), [`gpw-kpoint-uks-stress`](gpw-uks.md#gpw-kpoint-uks-stress), [`gpw-kpoint-uks-stress-gga`](gpw-uks.md#gpw-kpoint-uks-stress-gga), [`gpw-kpoints-uks`](gpw-uks.md#gpw-kpoints-uks), [`gpw-uks-blyp`](gpw-uks.md#gpw-uks-blyp), [`gpw-uks-revpbe`](gpw-uks.md#gpw-uks-revpbe), [`gpw-uks-rpbe`](gpw-uks.md#gpw-uks-rpbe), [`gpw-uks-smearing`](gpw-uks.md#gpw-uks-smearing) |
| [GPW orbital transformation (OT)](gpw-orbital-transformation.md) | [`ot-minimizer-water`](gpw-orbital-transformation.md#ot-minimizer-water), [`ot-uks-o2`](gpw-orbital-transformation.md#ot-uks-o2), [`ot-dftu`](gpw-orbital-transformation.md#ot-dftu), [`ot-dftu-kpoints`](gpw-orbital-transformation.md#ot-dftu-kpoints), [`ot-kpoints`](gpw-orbital-transformation.md#ot-kpoints), [`ot-uks-dftu`](gpw-orbital-transformation.md#ot-uks-dftu), [`ot-uks-kpoints`](gpw-orbital-transformation.md#ot-uks-kpoints) |
| [GPW Dudarev DFT+U](gpw-dft-plus-u.md) | [`gpw-dftu-nio`](gpw-dft-plus-u.md#gpw-dftu-nio), [`gpw-dftu-stress`](gpw-dft-plus-u.md#gpw-dftu-stress), [`gpw-dftu-kpoint-forces`](gpw-dft-plus-u.md#gpw-dftu-kpoint-forces), [`gpw-dftu-kpoint-stress`](gpw-dft-plus-u.md#gpw-dftu-kpoint-stress), [`gpw-dftu-kpoints`](gpw-dft-plus-u.md#gpw-dftu-kpoints) |
| [GPW DFT-D3 dispersion](gpw-d3.md) | [`gpw-d3-forces`](gpw-d3.md#gpw-d3-forces), [`gpw-d3-stress`](gpw-d3.md#gpw-d3-stress), [`gpw-d3-atm`](gpw-d3.md#gpw-d3-atm), [`gpw-d3-atm-forces`](gpw-d3.md#gpw-d3-atm-forces), [`gpw-d3-atm-stress`](gpw-d3.md#gpw-d3-atm-stress), [`gpw-d3bj-forces`](gpw-d3.md#gpw-d3bj-forces), [`gpw-d3bj-stress`](gpw-d3.md#gpw-d3bj-stress), [`gpw-pbe-d3bj-ice`](gpw-d3.md#gpw-pbe-d3bj-ice) |
| [GPW DFT-D4 dispersion](gpw-d4.md) | [`gpw-d4-water`](gpw-d4.md#gpw-d4-water), [`gpw-d4-forces`](gpw-d4.md#gpw-d4-forces), [`gpw-d4-stress`](gpw-d4.md#gpw-d4-stress), [`gpw-d4-atm`](gpw-d4.md#gpw-d4-atm), [`gpw-d4-atm-forces`](gpw-d4.md#gpw-d4-atm-forces), [`gpw-d4-atm-stress`](gpw-d4.md#gpw-d4-atm-stress), [`gpw-d4-kpoint-forces`](gpw-d4.md#gpw-d4-kpoint-forces) |
| [GPW Tkatchenko–Scheffler dispersion](gpw-tkatchenko-scheffler.md) | [`gpw-ts-ice`](gpw-tkatchenko-scheffler.md#gpw-ts-ice), [`gpw-ts-forces`](gpw-tkatchenko-scheffler.md#gpw-ts-forces), [`gpw-ts-kpoint-forces`](gpw-tkatchenko-scheffler.md#gpw-ts-kpoint-forces) |
| [GPW many-body dispersion (MBD@rsSCS)](gpw-mbd.md) | [`gpw-mbd-ice`](gpw-mbd.md#gpw-mbd-ice), [`gpw-mbd-periodic`](gpw-mbd.md#gpw-mbd-periodic), [`gpw-mbd-hirshfeld`](gpw-mbd.md#gpw-mbd-hirshfeld), [`gpw-mbd-forces`](gpw-mbd.md#gpw-mbd-forces), [`gpw-mbd-stress`](gpw-mbd.md#gpw-mbd-stress), [`gpw-mbd-kpoint-forces`](gpw-mbd.md#gpw-mbd-kpoint-forces), [`gpw-mbd-kpoint-stress`](gpw-mbd.md#gpw-mbd-kpoint-stress) |
| [GPW XDM dispersion](gpw-xdm.md) | [Isolated density-derived energy](gpw-xdm.md#isolated-density-derived-energy), [`gpw-xdm-ice`](gpw-xdm.md#gpw-xdm-ice), [`gpw-xdm-forces`](gpw-xdm.md#gpw-xdm-forces) |
| [GPW Hirshfeld-scaled MBD@rsSCS](gpw-hirshfeld.md) | [`gpw-hirshfeld-uks`](gpw-hirshfeld.md#gpw-hirshfeld-uks), [`gpw-hirshfeld-kpoints`](gpw-hirshfeld.md#gpw-hirshfeld-kpoints), [`gpw-hirshfeld-uks-kpoints`](gpw-hirshfeld.md#gpw-hirshfeld-uks-kpoints) |
| [GPW nonlocal vdW correlation (vdW-DF, vdW-DF2, rVV10, optB88-vdW)](gpw-vdw-df.md) | [`gpw-vdw-df-ice`](gpw-vdw-df.md#gpw-vdw-df-ice), [`gpw-rvv10-ice`](gpw-vdw-df.md#gpw-rvv10-ice), [`gpw-vdw-scf-potential`](gpw-vdw-df.md#gpw-vdw-scf-potential), [`gpw-vdw-multigrid`](gpw-vdw-df.md#gpw-vdw-multigrid), [`gpw-optb88-uks-kpoints`](gpw-vdw-df.md#gpw-optb88-uks-kpoints), [`gpw-optb88-vdw`](gpw-vdw-df.md#gpw-optb88-vdw), [`gpw-vdw-df2-ice`](gpw-vdw-df.md#gpw-vdw-df2-ice) |
| [GPW Berry-phase polarization](gpw-berry-phase.md) | [`periodic-berry-gpw-uks`](gpw-berry-phase.md#periodic-berry-gpw-uks) |
| [GPW maximally localized Wannier functions](gpw-wannier.md) | [`periodic-wannier-gpw`](gpw-wannier.md#periodic-wannier-gpw) |
| [Periodic correlated methods on GPW (MP2, RPA, GW)](gpw-periodic-mp2.md) | [`periodic-ri-mp2-si`](gpw-periodic-mp2.md#periodic-ri-mp2-si), [`periodic-scs-mp2-si`](gpw-periodic-mp2.md#periodic-scs-mp2-si), [`periodic-mp2-si`](gpw-periodic-mp2.md#periodic-mp2-si), [`periodic-mp2-kpoints`](gpw-periodic-mp2.md#periodic-mp2-kpoints), [`periodic-ump2-si`](gpw-periodic-mp2.md#periodic-ump2-si), [`periodic-ump2-kpoints`](gpw-periodic-mp2.md#periodic-ump2-kpoints), [`periodic-rpa-si`](gpw-periodic-mp2.md#periodic-rpa-si), [`periodic-rpa-finite-q`](gpw-periodic-mp2.md#periodic-rpa-finite-q), [`periodic-urpa-si`](gpw-periodic-mp2.md#periodic-urpa-si), [`periodic-urpa-kpoints`](gpw-periodic-mp2.md#periodic-urpa-kpoints), [`periodic-gw-si`](gpw-periodic-mp2.md#periodic-gw-si), [`periodic-gw-finite-q`](gpw-periodic-mp2.md#periodic-gw-finite-q), [`periodic-ugw-si`](gpw-periodic-mp2.md#periodic-ugw-si), [`periodic-ugw-kpoints`](gpw-periodic-mp2.md#periodic-ugw-kpoints), [`ugw-uks-rpbe`](gpw-periodic-mp2.md#ugw-uks-rpbe) |
| [GPW variable-cell relaxation (CELL_OPT)](gpw-variable-cell.md) | [`gpw-variable-cell-molopt`](gpw-variable-cell.md#gpw-variable-cell-molopt) |

## Plane-wave DFT

Norm-conserving plane-wave Kohn–Sham: energies, forces, stress, spin, smearing, band structure, polarization, Wannier functions, variable cell.

| Page | Page sections |
| ---- | -------- |
| [Plane-wave restricted Kohn–Sham DFT](pw-rks.md) | [`pw-lda-si`](pw-rks.md#pw-lda-si), [`pw-pbe-gga-si`](pw-rks.md#pw-pbe-gga-si), [`pw-analytic-stress-si`](pw-rks.md#pw-analytic-stress-si), [`mpi-pw-scaling-4rank`](pw-rks.md#mpi-pw-scaling-4rank) |
| [Plane-wave collinear spin-polarized Kohn–Sham](pw-collinear-spin.md) | [`pw-spin-polarized-o2`](pw-collinear-spin.md#pw-spin-polarized-o2), [`pw-spin-gga`](pw-collinear-spin.md#pw-spin-gga), [`pw-uks-kmesh-fe`](pw-collinear-spin.md#pw-uks-kmesh-fe) |
| [Plane-wave metallic smearing](pw-smearing.md) | [`pw-uks-fe-smearing`](pw-smearing.md#pw-uks-fe-smearing), [`pw-smearing-al`](pw-smearing.md#pw-smearing-al) |
| [Plane-wave band structure and density of states](pw-bands-dos.md) | [`bands-dos-si`](pw-bands-dos.md#bands-dos-si), [`bands-metallic-si`](pw-bands-dos.md#bands-metallic-si), [`bands-spin-si`](pw-bands-dos.md#bands-spin-si), [`bands-spin-metallic-si`](pw-bands-dos.md#bands-spin-metallic-si), [`dos-metallic-si`](pw-bands-dos.md#dos-metallic-si), [`dos-spin-si`](pw-bands-dos.md#dos-spin-si), [`dos-spin-metallic-si`](pw-bands-dos.md#dos-spin-metallic-si) |
| [Plane-wave Berry-phase polarization](pw-berry-phase.md) | [`berry-spin-si`](pw-berry-phase.md#berry-spin-si) |
| [Plane-wave periodic maximally localized Wannier functions](pw-wannier.md) | [`periodic-wannier-si`](pw-wannier.md#periodic-wannier-si), [`periodic-wannier-uks`](pw-wannier.md#periodic-wannier-uks) |
| [Plane-wave variable-cell relaxation](pw-variable-cell.md) | [`pw-variable-cell-si`](pw-variable-cell.md#pw-variable-cell-si) |

## Response and lattice dynamics

DFPT and finite-displacement phonons. Oracle: **Quantum ESPRESSO** for DFPT.

| Page | Page sections |
| ---- | -------- |
| [Plane-wave DFPT phonons](response-dfpt.md) | [`dfpt-phonon-si`](response-dfpt.md#dfpt-phonon-si), [`dfpt-gga-si`](response-dfpt.md#dfpt-gga-si), [`dfpt-spin-si`](response-dfpt.md#dfpt-spin-si), [`dfpt-gga-spin-si`](response-dfpt.md#dfpt-gga-spin-si), [`dfpt-metallic-si`](response-dfpt.md#dfpt-metallic-si), [`dfpt-spin-smearing`](response-dfpt.md#dfpt-spin-smearing), [`dfpt-gga-spin-smearing`](response-dfpt.md#dfpt-gga-spin-smearing), [`dfpt-incommensurate-si`](response-dfpt.md#dfpt-incommensurate-si), [`dfpt-spin-incommensurate`](response-dfpt.md#dfpt-spin-incommensurate), [`dfpt-finite-q-si`](response-dfpt.md#dfpt-finite-q-si), [`dfpt-gga-finite-q-si`](response-dfpt.md#dfpt-gga-finite-q-si), [`dfpt-finite-q-smearing`](response-dfpt.md#dfpt-finite-q-smearing), [`dfpt-finite-q-spin-smearing`](response-dfpt.md#dfpt-finite-q-spin-smearing), [`dfpt-gga-spin-finite-q-si`](response-dfpt.md#dfpt-gga-spin-finite-q-si), [`dfpt-gga-spin-finite-q-smearing`](response-dfpt.md#dfpt-gga-spin-finite-q-smearing) |
| [Finite-displacement crystal phonons](response-phonons.md) | [`phonon-dispersion-si`](response-phonons.md#phonon-dispersion-si), [`fd-phonon-supercell`](response-phonons.md#fd-phonon-supercell) |

## Semiempirical and tight binding

Family-locked oracles: NDDO → **OpenMOPAC**, DFTB → **DFTB+**, GFN-xTB → **xtb**; no cross-family pins.

| Page | Page sections |
| ---- | -------- |
| [Non-SCC DFTB0](semiempirical-dftb0.md) | [`dftb0-analytic-forces`](semiempirical-dftb0.md#dftb0-analytic-forces) |
| [SCC-DFTB2](semiempirical-dftb2.md) | [`dftb2-dftbplus-energy-pin`](semiempirical-dftb2.md#dftb2-dftbplus-energy-pin), [`dftb2-3ob-organic`](semiempirical-dftb2.md#dftb2-3ob-organic), [`dftb2-analytic-forces`](semiempirical-dftb2.md#dftb2-analytic-forces), [`spin-dftb2-o2`](semiempirical-dftb2.md#spin-dftb2-o2), [`dftb2-spin-analytic-forces`](semiempirical-dftb2.md#dftb2-spin-analytic-forces), [`dftb2-kpoints`](semiempirical-dftb2.md#dftb2-kpoints), [`dftb2-periodic-forces`](semiempirical-dftb2.md#dftb2-periodic-forces), [`dftb2-periodic-gamma`](semiempirical-dftb2.md#dftb2-periodic-gamma) |
| [SCC-DFTB3](semiempirical-dftb3.md) | [`dftb3-water-mio`](semiempirical-dftb3.md#dftb3-water-mio) |
| [Linear-response TD-DFTB (Casida)](semiempirical-td-dftb.md) | [`td-dftb-h2`](semiempirical-td-dftb.md#td-dftb-h2) |
| [GFN0-xTB](semiempirical-gfn0-xtb.md) | [`gfn0-xtb-forces`](semiempirical-gfn0-xtb.md#gfn0-xtb-forces), [`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian) |
| [GFN1-xTB](semiempirical-gfn1-xtb.md) | [`gfn1-xtb-organic`](semiempirical-gfn1-xtb.md#gfn1-xtb-organic), [`gfn1-xtb-forces`](semiempirical-gfn1-xtb.md#gfn1-xtb-forces) |
| [GFN2-xTB](semiempirical-gfn2-xtb.md) | [`oracle`](semiempirical-gfn2-xtb.md#oracle), [`gfn2-xtb-forces`](semiempirical-gfn2-xtb.md#gfn2-xtb-forces), [`gfn2-aes-fock`](semiempirical-gfn2-xtb.md#gfn2-aes-fock), [`gfn2-quadrupole-aes`](semiempirical-gfn2-xtb.md#gfn2-quadrupole-aes), [`gfn-xtb-analytic-hessian`](semiempirical-gfn2-xtb.md#gfn-xtb-analytic-hessian) |
| [IPEA-xTB](semiempirical-ipea-xtb.md) | [`oracle`](semiempirical-ipea-xtb.md#oracle), [`ipea-xtb-small`](semiempirical-ipea-xtb.md#ipea-xtb-small), [`ipea-xtb-forces`](semiempirical-ipea-xtb.md#ipea-xtb-forces), [`ipea-xtb-vip`](semiempirical-ipea-xtb.md#ipea-xtb-vip), [`ipea-xtb-analytic-hessian`](semiempirical-ipea-xtb.md#ipea-xtb-analytic-hessian) |

## Ab initio molecular dynamics

Born–Oppenheimer, Car–Parrinello, second-generation CPMD and extended-Lagrangian BOMD over the electronic-structure methods above.

| Page | Page sections |
| ---- | -------- |
| [Born–Oppenheimer molecular dynamics](dynamics-bomd.md) | [`gpw-bomd-water`](dynamics-bomd.md#gpw-bomd-water), [`pw-bomd-h`](dynamics-bomd.md#pw-bomd-h), [`gpw-bomd-kpoints`](dynamics-bomd.md#gpw-bomd-kpoints) |
| [Car–Parrinello molecular dynamics](dynamics-car-parrinello.md) | [`cpmd-water`](dynamics-car-parrinello.md#cpmd-water), [`cpmd-rhf-h2`](dynamics-car-parrinello.md#cpmd-rhf-h2), [`cpmd-uks`](dynamics-car-parrinello.md#cpmd-uks), [`cpmd-kpoints`](dynamics-car-parrinello.md#cpmd-kpoints), [`cpmd-uks-kpoints`](dynamics-car-parrinello.md#cpmd-uks-kpoints), [`cpmd-electronic-thermostat`](dynamics-car-parrinello.md#cpmd-electronic-thermostat), [`cpmd-rattle-water`](dynamics-car-parrinello.md#cpmd-rattle-water), [`cpmd-uks-thermostat-kpoints`](dynamics-car-parrinello.md#cpmd-uks-thermostat-kpoints) |
| [Second-generation Car–Parrinello MD](dynamics-second-gen-cpmd.md) | [`second-gen-cpmd-water`](dynamics-second-gen-cpmd.md#second-gen-cpmd-water), [`second-gen-cpmd-uks`](dynamics-second-gen-cpmd.md#second-gen-cpmd-uks), [`second-gen-cpmd-ot`](dynamics-second-gen-cpmd.md#second-gen-cpmd-ot), [`second-gen-cpmd-uks-ot`](dynamics-second-gen-cpmd.md#second-gen-cpmd-uks-ot), [`second-gen-cpmd-kpoints`](dynamics-second-gen-cpmd.md#second-gen-cpmd-kpoints), [`second-gen-cpmd-ot-kpoints`](dynamics-second-gen-cpmd.md#second-gen-cpmd-ot-kpoints), [`second-gen-cpmd-ot-uks-kpoints`](dynamics-second-gen-cpmd.md#second-gen-cpmd-ot-uks-kpoints) |
| [Extended-Lagrangian BOMD (XL-BOMD)](dynamics-xl-bomd.md) | [`xl-bomd-water`](dynamics-xl-bomd.md#xl-bomd-water), [`xl-bomd-rhf-water`](dynamics-xl-bomd.md#xl-bomd-rhf-water), [`xl-bomd-uks`](dynamics-xl-bomd.md#xl-bomd-uks), [`xl-bomd-kpoints`](dynamics-xl-bomd.md#xl-bomd-kpoints), [`xl-bomd-linearized-forces`](dynamics-xl-bomd.md#xl-bomd-linearized-forces), [`xl-bomd-linearized-kpoints`](dynamics-xl-bomd.md#xl-bomd-linearized-kpoints), [`xl-bomd-linearized-uks`](dynamics-xl-bomd.md#xl-bomd-linearized-uks), [`xl-bomd-uks-kpoints`](dynamics-xl-bomd.md#xl-bomd-uks-kpoints) |

## Classical and electrochemical MD

Ensembles, constraints, many-body potentials, electrodes, fields and polarizable models. Oracle: **LAMMPS** where the feature overlaps, **MetalWalls** for MetalWalls-only physics, literature otherwise.

| Page | Page sections |
| ---- | -------- |
| [Constant-pressure MD (NPT)](md-npt.md) | [`surface-tension-coupling`](md-npt.md#surface-tension-coupling) |
| [SHAKE, RATTLE, LINCS and SETTLE distance constraints](distance-constraints.md) | [RATTLE](distance-constraints.md#starting-and-continuing-rattle), [LINCS](distance-constraints.md#lincs), [SETTLE](distance-constraints.md#settle-for-rigid-water) |
| [Rigid water and virtual sites](md-constraints.md) | [`virtual-site-multi-topology`](md-constraints.md#virtual-site-multi-topology), [`four-site-tip4p-foothold`](md-constraints.md#four-site-tip4p-foothold) |
| [Many-body classical potentials (EAM, Stillinger–Weber)](md-manybody-potentials.md) | [`eam_cu`](md-manybody-potentials.md#eam_cu), [`sw_si`](md-manybody-potentials.md#sw_si) |
| [Constant-potential electrodes](md-constant-potential.md) | [`const-pot-bo-parallel-plate`](md-constant-potential.md#const-pot-bo-parallel-plate), [`const-pot-cg-large-electrode`](md-constant-potential.md#const-pot-cg-large-electrode), [`const-pot-charge-halo-mpi`](md-constant-potential.md#const-pot-charge-halo-mpi), [`const-pot-charge-observer`](md-constant-potential.md#const-pot-charge-observer), [`const-pot-il-edl-box`](md-constant-potential.md#const-pot-il-edl-box), [`per-electrode-eta`](md-constant-potential.md#per-electrode-eta), [`gaussian-electrode-charge`](md-constant-potential.md#gaussian-electrode-charge), [`electrode-charge-predictor`](md-constant-potential.md#electrode-charge-predictor), [`freeze-electrode-atoms`](md-constant-potential.md#freeze-electrode-atoms), [`piston-electrode-pz`](md-constant-potential.md#piston-electrode-pz), [`dipole-electrode-joint`](md-constant-potential.md#dipole-electrode-joint) |
| [Constant-charge electrodes](md-constant-charge.md) | [`const-charge-electrode`](md-constant-charge.md#const-charge-electrode) |
| [Thomas–Fermi electrode metallicity](md-thomas-fermi.md) | [`thomas-fermi-electrode`](md-thomas-fermi.md#thomas-fermi-electrode), [`voronoi-volume-tf`](md-thomas-fermi.md#voronoi-volume-tf) |
| [Electrode observables](md-electrode-observables.md) | [`capacitance-charge-fluctuation`](md-electrode-observables.md#capacitance-charge-fluctuation), [`charging-work-energy`](md-electrode-observables.md#charging-work-energy), [`potential-profile-observer`](md-electrode-observables.md#potential-profile-observer), [`species-density-profile`](md-electrode-observables.md#species-density-profile) |
| [External electric and displacement fields](md-electric-fields.md) | [`external-efield-md`](md-electric-fields.md#external-efield-md), [`oscillating-efield-md`](md-electric-fields.md#oscillating-efield-md), [`finite-field-single-electrode`](md-electric-fields.md#finite-field-single-electrode), [`constant-d-polarization-feedback`](md-electric-fields.md#constant-d-polarization-feedback) |
| [Polarizable and fluctuating-charge models](md-polarizable.md) | [`pim-induced-dipole-bulk`](md-polarizable.md#pim-induced-dipole-bulk), [`pim-npt-polarizable-il`](md-polarizable.md#pim-npt-polarizable-il), [`extended-lagrangian-dipoles`](md-polarizable.md#extended-lagrangian-dipoles), [`qeq-fluctuating-charge`](md-polarizable.md#qeq-fluctuating-charge), [`maze-symplectic-charge-dynamics`](md-polarizable.md#maze-symplectic-charge-dynamics) |

## Force fields

Pair styles pinned against **LAMMPS**.

| Page | Page sections |
| ---- | -------- |
| [Classical short-range pair styles and walls](forcefield-pair-styles.md) | [`born-repulsion-foothold`](forcefield-pair-styles.md#born-repulsion-foothold), [`buckingham-pair-lammps`](forcefield-pair-styles.md#buckingham-pair-lammps), [`fumi-tosi-nacl`](forcefield-pair-styles.md#fumi-tosi-nacl), [`steele-wall-argon`](forcefield-pair-styles.md#steele-wall-argon) |

## Long-range electrostatics

Ewald / PME / slab corrections.

| Page | Page sections |
| ---- | -------- |
| [Ewald and PME electrostatics](longrange-ewald-pme.md) | [`slab-2d-ewald-foothold`](longrange-ewald-pme.md#slab-2d-ewald-foothold) |

## Sampling and free energy

| Page | Page sections |
| ---- | -------- |
| [Free-energy methods](sampling-free-energy.md) | [`constant-force-pull-ion`](sampling-free-energy.md#constant-force-pull-ion) |

## Two-layer mechanical ONIOM

Use `QmmmOniom` once for the vacuum model and the classical correction.
It adds the full shifted LJ energy and subtracts the same LJ energy on
the model atoms. Supply a diagonal per force-field type for
Lorentz–Berthelot mixing or explicit pair coefficients. The common cutoff
applies to both terms, and the neighbor list of the driver must cover it.
Set the third constructor argument to `true` to
include truncated Coulomb in both terms and supply the parent charges.
Coincident sites with a nonzero LJ well depth or two nonzero charges
when Coulomb is enabled raise an error that identifies both rows.

Python `Evaluate.set_evaluator` raises `ValueError` for a second
`QmmmOniom` or for combining it with `atv.potentials.pair.LJCut`,
`atv.potentials.pair.LJCutCoulLong`, `atv.potentials.pair.LJDipoleCut` or
`atv.potentials.pair.LJSFDipoleSF`.
Disabling ONIOM Coulomb allows a separate `atv.potentials.pair.CoulCut`.
The LJ conflict remains because ONIOM still evaluates the LJ interaction.
These checks apply in either registration order. In C++, avoid registering
the same classical interaction separately because it would count twice.

In Python, use a molpy unsigned integer column for the mask. One selects
a model atom and zero selects an environment atom. The mask stays on the
input Frame. The evaluator borrows the engine and retains its Python owner.

In a fixed periodic cell, choose a compact model. Every selected atom must
belong to the intended molecule when placed at its nearest image to the
first selected atom. Each cut O–C bond in the example gives a hydrogen
at 0.709 of the nearest O–C displacement from the reconstructed O. Its
force goes to O and C in fractions 0.291 and 0.709. No image history is
needed. The capped molecule sees vacuum. Both classical sums include all
real pairs within the cutoff in their respective regions, with no bonded
exclusions. Only the LJ energy is shifted to zero at the cutoff. There is
no long-range electrostatic sum or cell virial, so avoid pressure control
and stress criteria.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.from_lengths_tilts([16.0, 17.0, 18.0], [3.0, -2.0, 2.0])
atoms = molpy.Block()
atoms.insert("x", np.array([0.69, 15.85, 13.10]))
atoms.insert("y", np.array([0.76, 0.40, 3.43]))
atoms.insert("z", np.array([0.46, 0.12, 17.65]))
atoms.insert("atomic_number", np.array([1, 8, 6], np.uint64))
atoms.insert("type_id", np.array([1, 2, 3], np.uint64))
atoms.insert("qm", np.array([1, 1, 0], np.uint64))
atoms.insert("charge", np.array([0.24, -0.41, 0.19]))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in {"atomi": 1, "atomj": 2, "type_id": 1}.items():
    bonds.insert(key, np.array([value], np.uint64))
frame["bonds"] = bonds
coeff = atv.potentials.pair.LJTypeCoeff
lj = [coeff(1, 1, 0.006, 0.68), coeff(2, 2, 0.011, 0.92), coeff(3, 3, 0.009, 1.12)]
rhf = atv.scf.RHF("STO-3G", tol=1e-11)
rhf.set_convergence(1e-11, residual=1e-8)
term = atv.semiempirical.QmmmOniom(lj, 5.5, with_coulomb=True).set_evaluator(rhf)
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(5.5, 0.3))
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
print(term.last_high_energy(), term.last_low_real_energy(), term.last_low_model_energy())
```

This C++ example selects the two hydrogens in an unbonded H₂–Ar cluster.
It uses metal units (Å and eV).

```cpp
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(3);
    frame.block("atoms").insert("qm", cpu::ColumnSpec{
        ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i == 1 ? 18 : 1;
        frame.span(kAtom_type)[i] = i == 1 ? 2 : 1;
        frame.span(cpu::kAtomQm)[i] = i != 1;
    }
    frame.span(kAtom_x)[1] = 3.8;
    frame.span(kAtom_x)[2] = 0.78;
    cpu::QmmmOniom term({{1, 1, 0.016, 0.69}, {2, 2, 0.011, 3.38}}, 6.0);
    cpu::scf::RHF high{cpu::scf::BasisSet::STO3G};
    term.set_evaluator_ref(high);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{6.0, 0.3});
    eval.on(evaluate::Phase::evaluate).add_ref(term);
    eval.build();
    eval.run(frame);
    std::cout << frame.meta.get(kEnergy) << " eV\n";
}
```

Keep membership and species fixed by atom tag during a run. Rebuild for
a different model. Use a single rank and keep the molecule in one image.
Each bond crossing the mask produces a hydrogen only in the high model.
At fraction `g = term.link_scale()` from the QM host toward its MM partner,
the hydrogen passes fractions `1-g` and `g` of its force to those atoms.

## Three-layer mechanical ONIOM

Use a second unsigned mask, `atoms.qm_intermediate`, for the intermediate
region I. It must contain every atom in the inner model S (`atoms.qm`).
Both masks must be nonempty, binary and fixed by tag. The total energy is
H(S) − M(S) + M(I) − L(I) + L(R), where R is the whole Frame.
The first three terms give `frame.meta["energy_electronic"]`.

Pass two distinct RHF engines to `set_middle_evaluators(intermediate, model)`
in that order. Use the same molecular Hamiltonian and basis for both.
Set each charge for its own capped molecule, with an even electron count.
When the masks coincide, equivalent RHF engines share one middle solve.
Different orbital cutoffs, CFMM parameters or SCF settings keep both solves.
Mask errors identify the affected column, `atoms.qm` or `atoms.qm_intermediate`.
The high engine must be a third instance. In C++, keep both borrowed engines
alive for the duration of the run after calling `set_middle_evaluators_ref`.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [-2.8, 1.7, 1.2], [1.2, 0.4, 0.2], [3.8, 1.2, -0.8], [4.9, 0.8, -0.4]])
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values.copy())
atoms.insert("atomic_number", np.array([1, 18, 1, 1, 1], np.uint64))
atoms.insert("type_id", np.array([1, 2, 1, 1, 1], np.uint64))
atoms.insert("qm", np.array([1, 0, 1, 0, 0], np.uint64))
atoms.insert("qm_intermediate", np.array([1, 0, 1, 1, 1], np.uint64))
frame["atoms"] = atoms
lj = [atv.potentials.pair.LJTypeCoeff(1, 1, 0.016, 0.69), atv.potentials.pair.LJTypeCoeff(2, 2, 0.011, 3.38)]
term = atv.semiempirical.QmmmOniom(lj, 6.0).set_evaluator(atv.scf.RHF("6-31G", tol=1e-12))
term.set_middle_evaluators(atv.scf.RHF("STO-3G", tol=1e-12), atv.scf.RHF("STO-3G", tol=1e-12))
driver = atv.Evaluate(units="metal").set_evaluator(term)
driver.set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
driver.run(frame)
print(frame.meta["energy"], frame.meta["energy_electronic"], frame["atoms"]["fx"])
print(term.last_middle_model_energy(), term.last_middle_intermediate_energy())
```

Use one rank. In a periodic cell the model and intermediate regions must
each be compact about their own first atom. Each cut bond adds a hydrogen
to the corresponding quantum region. Both inner calculations share the
same cap positions. The classical terms use only real atoms.
`last_n_links()` counts inner cuts and `last_n_intermediate_links()` counts
intermediate cuts. Energies are reported before applying signs, in run units.
`last_low_model_energy()` reports the subtracted classical energy, L(I)
for three layers, also available as `last_low_intermediate_energy()`.
Equal masks with identical middle settings reduce to two layers. In that
case a single middle solve supplies both diagnostic energies.
