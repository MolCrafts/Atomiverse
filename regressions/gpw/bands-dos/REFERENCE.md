# gpw/bands-dos

These archived cases have separate oracle records. The public comparison lives in `benchmarks/periodic/gpw_spectra.py`.


## Reference — GPW band structure on diamond Si (bct 4-atom cell)

### Method

Closed-shell GPW Kohn–Sham DFT (PBE) with **Monkhorst–Pack SCF** followed by
**non-self-consistent band structure** on a high-symmetry fractional path:
freeze \(V_\mathrm{eff}\) from the SCF density \(\rho=\sum_k w_k\rho_k\), rebuild
\(H_k=T_k+V_\mathrm{nl}^k+V^k[V_\mathrm{eff}]\) at each path k, diagonalize.

Public API:

```cpp
cpu::gpw::GpwDft dft{{cpu::gpw::Kind{Si, basis, pot}}, /*cutoff_ry=*/150.0,
                     cpu::xc::XCType::PBE};
dft.ngrids = 1;
dft.k_mesh[0] = dft.k_mesh[1] = dft.k_mesh[2] = 2;
dft.n_occ = 8;
dft.build(frame);       // positions [Å], Z in kAtom_atomic_number, orthorhombic box [Å]
cpu::gpw::Bands bands;  // members: n_bands, kfrac / set_diamond_path
auto br = bands.compute(dft, frame);
// br.eigenvalues_ha[ik][ib], gap_ha, e_vbm_ha, e_cbm_ha [Hartree]
```

No public `*Config`, no factories. Twin class: CP2K Quickstep
`&PRINT &BAND_STRUCTURE` on GTH-GPW Si.

### System

| | |
| --- | --- |
| Lattice | Diamond Si, bct 4-atom cell: \(a=5.43\) Å; cell \((a/\sqrt2,a/\sqrt2,a)\) |
| Atoms (fractional) | (0,0,0), (½,½,½), (½,0,¼), (0,½,¾) |
| Basis | DZVP-MOLOPT-GTH (Si) |
| Pseudopotential | GTH-PBE-q4 |
| Valence | 16 e⁻ → `n_occ = 8` |
| XC | PBE |
| Density cutoff | 150 Ry, NGRIDS 1 |
| SCF k mesh | MONKHORST-PACK 2×2×2, time-reversal fold |
| Path | Γ–X–W–L–Γ–K fractional, `n_seg=4` → 16 k |
| SCF | DIIS, tol \(10^{-8}\) Ha, EPS_DEFAULT \(10^{-7}\) |

**Note:** SPECIAL_POINT labels match the FCC diamond path list; on the **bct**
reciprocal lattice they are not the FCC absolute X/W/L. The twin compares ATV
and CP2K on the **same fractional list**. On this cell both codes place VBM and
CBM at Γ (direct gap on the path).

### Offline CP2K pin

- **Engine:** CP2K **2026.1** (`cp2k.psmp`), source build
  `/nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install`
  (`env.sh` → git:5e54ba2).
- **Input:** `tools/cp2k_oracle/inputs/gpw-bands-si.inp`
  (CUTOFF 150, NGRIDS 1, MP 2 2 2, PBE, EPS_SCF 1e-8, BAND_STRUCTURE NPOINTS 4).
- **Run (offline only; never in ctest):**
  ```bash
  source /nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install/env.sh
  ln -sf $CP2K_DATA_DIR/{BASIS_MOLOPT,GTH_POTENTIALS} .
  OMP_NUM_THREADS=8 mpirun -np 1 cp2k.psmp -i gpw-bands-si.inp -o gpw-bands-si.out
  ```
- **Date:** 2026-08-01.

| Quantity | CP2K pin | ATV first green | Tolerance |
| --- | --- | --- | --- |
| \(E_\mathrm{tot}\) [Ha] | **−15.802416412655166** | −15.8023941333 | **1e-3 Ha** |
| Path gap [eV] | **0.893516** (Γ→Γ) | 0.894761 | **50 meV** |
| Γ local gap [eV] | 0.893516 | 0.894761 | 50 meV |

Key log lines:

- `ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -15.802416412655166`
- Band file `si_gpw_bands`: Point 1 (Γ) band 8 = 5.172733 eV (occ), band 9 = 6.066249 eV (empty).

CP2K BAND_STRUCTURE used NPOINTS 4 (21 path k); ATV `n_seg=4` uses 16 path k with
the same special points. Gap is fixed by the special-point spectrum (Γ).

### Fair wall (matched twin job)

| | Wall [s] | Threads |
| --- | --- | --- |
| ATV (`reg_gpw-bands-si`, SCF + NSCF path) | **6.66** | 1 MPI × OMP 8 |
| CP2K (`gpw-bands-si.inp`, ENERGY + BAND_STRUCTURE) | **1.90** | 1 MPI × OMP 8 |

**Ratio \(T_\mathrm{ATV}/T_\mathrm{CP2K} = 3.51\)** (≤ 10). Warm re-runs; same
binary pins as above.

### Acceptance gates (regression)

1. SCF converges; \(E\) finite; \(|E-E_\mathrm{CP2K}|\le 10^{-3}\) Ha.
2. Path has 16 k (`n_seg=4`), eigenvalues sorted, `n_bands` per k.
3. Path includes Γ and X; min local gap > 0.
4. Path gap and Γ local gap within 50 meV of CP2K 0.893516 eV.
5. VBM and CBM at Γ (twin character on this bct path).


## REFERENCE — gpw-bands-metallic

### Oracle

| Field | Value |
| --- | --- |
| Code | **CP2K 2026.1** (`cp2k.psmp`, git:5e54ba2) |
| Twin | `tools/cp2k_oracle/inputs/gpw-bands-metallic/na_bcc_smear_bands.inp` |
| Class | Quickstep GTH-GPW RKS + SMEAR FERMI_DIRAC + `&PRINT &BAND_STRUCTURE` |
| System | BCC Na conventional 2-atom, DZVP-MOLOPT-SR-GTH + GTH-PBE-q9, PADE, MP 2×2×2 |

### Pins

| Quantity | Value | Tol |
| --- | --- | --- |
| Free energy \(F\) | −92.76606171457482 Ha (CP2K 2026.2) | \(10^{-3}\) Ha |
| \(E_F\) class | 0.054478 Ha (CP2K dos-metallic twin) | 0.05 Ha |
| Metallic character | path spectrum straddles \(E_F\) | product |

### Na path grid diagnostics

CP2K 2026.2 (`cp2k.psmp`, revision `9e9476c`) ran the 16-point
`tools/cp2k_oracle/inputs/gpw-bands-metallic/na_bcc_smear_bands.inp`
deck above. For the second run change only `CUTOFF 150` to `CUTOFF 600`.
Both use `NGRIDS 1`, `EPS_DEFAULT 1.0E-7` and Broyden mixing with
`ALPHA 0.4`. The SCF converged in 8 and 7 steps respectively.

| CP2K output field | 150 Ry | 600 Ry |
| --- | ---: | ---: |
| PW_GRID bounds on each axis | −16 to 15 | −32 to 31 |
| Volume element (bohr³) | 0.1553E-01 | 0.1941E-02 |
| Electronic density on regular grids (e) | −17.9739432300 | −17.9999956827 |
| Core density on regular grids (e) | 18.0037296622 | 17.9999999209 |
| Total charge density on r-space grids (e) | 0.0297864322 | 0.0000042381 |
| Total charge density g-space grids (e) | 0.0297864322 | 0.0000042381 |
| Overlap energy of the core charge distribution (Ha) | 0.00000000000000 | 0.00000000000000 |
| Self energy of the core charge distribution (Ha) | −253.88531259649037 | −253.88531259649037 |
| Core Hamiltonian energy (Ha) | 67.55104192220321 | 68.17404602632286 |
| Hartree energy (Ha) | 107.37422539781038 | 104.33685630493265 |
| Exchange-correlation energy (Ha) | −13.80576341590185 | −13.89720207184935 |
| Electronic entropic energy (Ha) | −0.00025302219927 | −0.00032384956403 |
| Fermi energy (Ha) | 0.05447818578681 | 0.05271806229585 |
| Total energy (Ha) | −92.76606171457486 | −95.27193618780902 |

The sampled charges retain CP2K's signs and quadrature errors. The 18-electron
occupation constraint applies to the weighted mesh occupations. Compare the
finite-temperature total energy at each cutoff directly, including the
entropic term, within 0.001 Ha. Keep the historical Atomiverse freeze below
as a separate baseline check.

### Fair wall

| Side | Wall |
| --- | --- |
| ATV (OMP=8, first green 2026-08-04) | 1.77 s (`ATV_WALL_S`) |
| CP2K twin | run offline; gate \(r\le 10\) |


## REFERENCE — gpw-bands-uks

### Oracle

| Field | Value |
| --- | --- |
| Code | **CP2K 2026.1** (`cp2k.psmp`, git:5e54ba2) |
| Twin | `tools/cp2k_oracle/inputs/gpw-bands-uks/si_uks_bands.inp` |
| Class | Quickstep GTH-GPW collinear UKS + `&PRINT &BAND_STRUCTURE` |
| System | Diamond Si BCT 4-atom, DZVP-MOLOPT-GTH + GTH-PBE-q4, PBE, MP 2×2×2 |

### Pins

| Quantity | Value | Tol |
| --- | --- | --- |
| \(E_{\mathrm{tot}}\) | −15.802416412655198 Ha | \(10^{-3}\) Ha |
| Path gap (closed-shell UKS ≡ RKS) | 0.893516 eV class | 80 meV |
| \(n_{\mathrm{spin}}\) | 2 | exact |
| α≡β spectrum (closed shell) | max\|Δ\| < 1e-6 Ha | product |

### Fair wall

| Side | Wall |
| --- | --- |
| ATV (OMP=8, first green 2026-08-04) | 7.56 s (`ATV_WALL_S`) |
| CP2K twin | run offline; gate \(r\le 10\) |


## Reference — Multi-k GPW density of states on diamond Si (BCT 4-atom)

### Method

Closed-shell GPW Kohn–Sham DFT (PBE) with **Monkhorst–Pack multi-k sampling**
and a **Gaussian-broadened density of states** on the SCF mesh eigenvalues
\(\varepsilon_{nk}\). Matched algorithm class: CP2K Quickstep GPW +
`&KPOINTS SCHEME MONKHORST-PACK 2 2 2` + `&PRINT &DOS` (histogram of the
same multi-k spectrum class; ATV uses continuous Gaussian broadening rather
than a raw histogram — absolute \(D(E)\) is not a pin).

Public API: `cpu::gpw::Dos` members (`k_mesh`, `sigma_ha`, `n_bins`, …) and
`DosResult compute(GpwDft&, atoms)`. Free math helpers `gap_from_spectrum`,
`gaussian_dos`, `integrate_dos_to`. No public `*Config`, no factories.
Lookup constructors `GaussianBasis(Element::Si, "DZVP-MOLOPT-GTH")` /
`GthPotential(Element::Si, "GTH-PBE-q4")`.

### System

| | |
| --- | --- |
| Lattice | a = 5.43 Å (10.26120 Bohr); cell = (a/√2, a/√2, a) BCT |
| Atoms (fractional) | (0,0,0), (½,½,½), (½,0,¼), (0,½,¾) |
| Basis | DZVP-MOLOPT-GTH (Si) |
| Pseudopotential | GTH-PBE-q4 |
| Valence | 16 e⁻ → n_occ = 8 |
| XC | PBE |
| Density cutoff | 150 Ry, NGRIDS 1 |
| k mesh | MONKHORST-PACK 2×2×2, time-reversal folded → 4 k |
| SCF | DIIS depth 6, tol 1e-8 Ha, EPS_DEFAULT 1e-7 |
| DOS | Gaussian \(\sigma = 0.025\) Ha (~0.68 eV), 400 bins |

### Offline CP2K pin

- **Engine:** CP2K **2026.1** (`cp2k.psmp`), source install
  `/nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install`
  (`env.sh` → binary; git **5e54ba2**; `cp2kflags: omp libint fftw3 libxc elpa
  parallel scalapack mpi_f08 spglib`; GCC 14.3.0).
- **Input:** `tools/cp2k_oracle/inputs/gpw-dos-si/si_gpw_dos.inp`
  (CUTOFF 150, NGRIDS 1, MONKHORST-PACK 2 2 2, PBE, EPS_SCF 1e-8, `&PRINT &DOS`).
- **Run (offline only; never in ctest):**
  ```bash
  source /nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install/env.sh
  export OMP_NUM_THREADS=4
  cd /tmp && ln -sf $CP2K_DATA_DIR/{BASIS_MOLOPT,GTH_POTENTIALS} .
  mpirun -np 1 cp2k.psmp -i si_gpw_dos.inp -o si_gpw_dos.out
  ```
- **Date:** 2026-08-01
- **Host:** arrhenius (login node; 1 MPI × OMP=4)

| Quantity | CP2K pin | Tolerance (regression) |
|----------|----------|------------------------|
| E_tot [Ha] | **−15.802416412655166** | **1e-3 Ha** |
| DOS character | open gap; occupied integral ≈ 16 | gap ≥ 0.1 eV; n_elec ± 1.5 |

Key log lines:

```
  *** SCF run converged in    13 steps ***
  Total energy:                                               -15.80241641265517
   Calculate DOS at iteration step                                   0
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -15.802416412655166
 CP2K                                 1  1.0    0.004    0.004    2.595    2.595
```

Note: CP2K warns that **PDOS is not implemented for k points**; total DOS
print (`&PRINT &DOS`) still runs and writes `*.dos`. Absolute \(D(E)\) is
not compared (histogram vs Gaussian).

#### Atomiverse first-green (2026-08-01, OMP=4 Release)

| Quantity | Value |
| --- | --- |
| \(E_{\mathrm{tot}}\) | **−15.802394133256 Ha** |
| \(\lvert\Delta E\rvert\) vs CP2K | \(2.23 \times 10^{-5}\) Ha |
| gap (integer-fill VBM–CBM) | **3.953 eV** |
| \(\int^{E_{\mathrm{vbm}}} D(E)\,dE\) | **14.84** (target 16 ± 1.5; Gaussian tails) |
| n_kpts (TR-folded) | 4 |
| n_bands (AO spectrum) | 52 |
| Wall SCF+DOS | **4.209 s** |

### Dual gate

1. **Energy** vs offline CP2K twin (\(|\Delta E| \le 10^{-3}\) Ha).
2. **DOS character:** multi-k payload (`n_kpts ≥ 2`), open gap ≥ 0.1 eV,
   \(D(E) \ge 0\) with a positive peak, occupied integral ≈ \(n_e\).

### Perf gate

| Side | Wall [s] | Notes |
|------|----------|--------|
| CP2K 2026.1 | **2.595** | 1 MPI × OMP=4, `CP2K` timer MAXIMUM |
| Atomiverse | **4.209** | Release, OMP=4, SCF + Gaussian DOS |

`ratio = T_atv / T_cp2k = 4.209 / 2.595 ≈ **1.62**` (≤ 10 ✓).

`perf_exempt` = false; `within_10x` = true; fair twin only (same GTH-GPW
Si multi-k SCF job class).

### Citations

- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW.
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE.
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — MP mesh.
- CP2K Quickstep `&PRINT &DOS` / multi-k MO eigenvalues (qs_dos.F).

### Provenance

- Twin input: `tools/cp2k_oracle/inputs/gpw-dos-si/si_gpw_dos.inp`
- Sibling energy twin: `gpw-kpoints-si` (same geometry / cutoff / mesh)
- PW pattern: `cpu::pw::Dos` / `reg_bands-dos-si`


## Reference — multi-k GPW metallic DOS (BCC Na, FD smear)

### Method

Closed-shell **GPW** Kohn–Sham free-energy SCF with **Fermi–Dirac metallic
occupation smearing** and a **Gaussian-broadened density of states** on the
SCF multi-k eigenvalues \(\varepsilon_{nk}\). Occupied integral uses the SCF
Fermi level:

\[
n_{\mathrm{elec\_to\_EF}} = \int_{-\infty}^{E_F} D(E)\,dE
\qquad\text{(target }\approx N_e\text{)}
\]

Matched algorithm class: CP2K Quickstep GPW +
`&KPOINTS SCHEME MONKHORST-PACK 2 2 2` + `&SMEAR FERMI_DIRAC` +
`&PRINT &DOS` (histogram of the same multi-k spectrum class; ATV uses
continuous Gaussian broadening — absolute \(D(E)\) is not a pin).

Public API: `GpwDft` members `smearing` / `degauss` / `extra_bands` and
`cpu::gpw::Dos` (`k_mesh`, `sigma_ha`, `n_bins`) → `DosResult` with
`e_fermi_ha` and `n_elec_to_vbm` (cut at \(E_F\) under smear). No public
`*Config`, no factories. Lookup constructors
`GaussianBasis(Element::Na, "DZVP-MOLOPT-SR-GTH")` /
`GthPotential(Element::Na, "GTH-PBE-q9")`.

### System

| | |
| --- | --- |
| Lattice | BCC conventional cubic \(a = 4.225\) Å (2 Na) |
| Positions | (0,0,0), (½,½,½) |
| Basis | DZVP-MOLOPT-SR-GTH (Na) |
| Pseudopotential | GTH-PBE-q9 |
| Valence | 18 e⁻ → `n_occ = 9` seed |
| XC | PADE (LDA) |
| Density cutoff | 150 Ry, NGRIDS 1 (ATV single grid) |
| k mesh | MONKHORST-PACK 2×2×2, time-reversal folded → 4 k |
| Smear | Fermi–Dirac, `degauss = 0.02` Ry (\(T_e \approx 3157.75\) K) |
| Extra bands | 4 |
| SCF | DIIS depth 6, tol 1e-6 Ha, EPS_DEFAULT 1e-7, mix 0.4 |
| DOS | Gaussian \(\sigma = 0.025\) Ha, 400 bins |

### Offline CP2K pin (algorithm twin)

- **Engine:** CP2K **2026.1** (`cp2k.psmp`), source install
  `/nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install`
  (`env.sh` → binary; git **5e54ba2**; `cp2kflags: omp libint fftw3 libxc elpa
  parallel scalapack mpi_f08 spglib`; GCC 14.3.0).
- **Input:** `tools/cp2k_oracle/inputs/gpw-dos-metallic/na_bcc_fd_dos.inp`
  (CUTOFF 150, NGRIDS 1, MP 2×2×2, PADE, FERMI_DIRAC \(T_e=3157.75\) K,
  ADDED_MOS 4, EPS_SCF 1e-6, `&PRINT &DOS`).
- **Run (offline only; never in ctest):**
  ```bash
  source /nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install/env.sh
  export OMP_NUM_THREADS=4
  cd /tmp/atv-gpw-dos-metallic-cp2k
  ln -sf $CP2K_DATA_DIR/{BASIS_MOLOPT,GTH_POTENTIALS} .
  mpirun -np 1 cp2k.psmp -i na_bcc_fd_dos.inp -o na_bcc_fd_dos.out
  ```
- **Date:** 2026-08-01
- **Host:** arrhenius (login node; 1 MPI × OMP=4)

| Quantity | CP2K pin | Role in regression |
|----------|----------|--------------------|
| \(F\) / \(E_{\mathrm{tot}}\) [Ha] | **−92.766060953857320** | Algorithm twin energy (not absolute dual gate) |
| \(E_F\) [Ha] | **0.05447820003643** | Character pin \(\lvert\Delta E_F\rvert \le 0.02\) Ha |
| DOS write | `na_bcc_fd_dos-1.dos` (histogram) | Absolute \(D(E)\) not compared |
| SCF steps | 13 | — |

Key log lines:

```
  *** SCF run converged in    13 steps ***
  Fermi energy:                                                 0.05447820003643
  Total energy:                                               -92.76606095385732
   Calculate DOS at iteration step                                   0
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -92.766060953857320
 CP2K                                 1  1.0    0.004    0.004    0.499    0.499
```

Compare the total free energy directly to CP2K. The table below records
the earlier grid-sampled implementation for reproducibility.

#### Atomiverse free-energy freeze + first-green DOS (2026-08-01)

| Quantity | Value |
| --- | --- |
| Free energy \(F\) | **−92.126330608378 Ha** (freeze; tol \(10^{-4}\) Ha) |
| \(E_F\) | **0.055826 Ha** (\(\lvert\Delta E_F\rvert\) vs CP2K \(1.35\times 10^{-3}\) Ha) |
| \(\int^{E_F} D(E)\,dE\) | **17.999** (target 18 ± 2) |
| n_kpts (TR-folded) | 4 |
| n_bands (AO spectrum) | 18 |
| Wall SCF+DOS (OMP=4) | **2.736 s** |

### Dual gate

1. **Free energy** vs CP2K \(\lvert\Delta F\rvert \le 10^{-3}\) Ha.
2. **Metallic DOS character:** multi-k (`n_kpts ≥ 2`), finite \(E_F\) within
   0.02 Ha of the CP2K twin, \(D(E) \ge 0\) with a positive peak,
   \(\int^{E_F} D \approx 18\).

### Perf gate

| Side | Wall [s] | Notes |
|------|----------|--------|
| CP2K 2026.1 | **0.499** | 1 MPI × OMP=4, `CP2K` timer MAXIMUM |
| Atomiverse | **2.736** | Release, OMP=4, SCF + Gaussian DOS |

`ratio = T_atv / T_cp2k = 2.736 / 0.499 ≈ **5.48**` (≤ 10 ✓).

`perf_exempt` = false; `within_10x` = true; fair twin only (same GTH-GPW
Na multi-k FD SCF + DOS job class).

### Citations

- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW.
- N. D. Mermin, *Phys. Rev.* **137**, A1441 (1965) — free-energy occupations.
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — MP mesh.
- CP2K Quickstep `&SMEAR` / `&PRINT &DOS` / multi-k MO eigenvalues.

### Provenance

- Twin input: `tools/cp2k_oracle/inputs/gpw-dos-metallic/na_bcc_fd_dos.inp`
- Sibling metallic forces: `reg_gpw-metallic-forces`
- Sibling fixed-occ DOS: `reg_gpw-dos-si`
- PW metallic DOS pattern: `reg_dos-metallic-si`


## Reference — Multi-k GPW collinear UKS density of states (diamond Si BCT)

### Method

Collinear unrestricted Kohn–Sham GPW DFT (PBE LSD) with **Monkhorst–Pack
multi-k sampling** and a **Gaussian-broadened dual-spin density of states**
on the SCF mesh eigenvalues \(\varepsilon_{nk}^\sigma\). Matched algorithm
class: CP2K Quickstep GPW + `LSD` + `MULTIPLICITY 1` +
`&KPOINTS SCHEME MONKHORST-PACK 2 2 2` + `&PRINT &DOS` (histogram of the
same multi-k dual-spin spectrum class; ATV uses continuous Gaussian
broadening rather than a raw histogram — absolute \(D(E)\) is not a pin).

Public API: `cpu::gpw::GpwDft` with `n_alpha`/`n_beta` (UKS) +
`cpu::gpw::Dos` members (`k_mesh`, `sigma_ha`, `n_bins`, …) and
`DosResult compute(GpwDft&, atoms)` filling `nspin=2`, `dos_alpha`,
`dos_beta`, total `dos`. Free math helpers `gap_from_spectrum`,
`gaussian_dos` (\(g=1\) per spin-orbital), `integrate_dos_to`. No public
`*Config`, no factories. Lookup constructors
`GaussianBasis(Element::Si, "DZVP-MOLOPT-GTH")` /
`GthPotential(Element::Si, "GTH-PBE-q4")`.

Product surface landed with `gpw-dos-si` (RKS foothold); this slug is the
**dedicated UKS pin** on that path.

### System

| | |
| --- | --- |
| Lattice | a = 5.43 Å (10.26120 Bohr); cell = (a/√2, a/√2, a) BCT |
| Atoms (fractional) | (0,0,0), (½,½,½), (½,0,¼), (0,½,¾) |
| Basis | DZVP-MOLOPT-GTH (Si) |
| Pseudopotential | GTH-PBE-q4 |
| Valence | 16 e⁻ → \(N_\alpha = N_\beta = 8\) (multiplicity 1) |
| XC | PBE (spin-resolved LSD path) |
| Density cutoff | 150 Ry, NGRIDS 1 |
| k mesh | MONKHORST-PACK 2×2×2, time-reversal folded → 4 k |
| SCF | DIIS depth 6, tol 1e-8 Ha, EPS_DEFAULT 1e-7 |
| DOS | Gaussian \(\sigma = 0.025\) Ha (~0.68 eV), 400 bins |

### Offline CP2K pin

- **Engine:** CP2K **2026.1** (`cp2k.psmp`), source install
  `/nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install`
  (`env.sh` → binary; git **5e54ba2**; `cp2kflags: omp libint fftw3 libxc elpa
  parallel scalapack mpi_f08 spglib`; GCC 14.3.0).
- **Input:** `tools/cp2k_oracle/inputs/gpw-dos-uks/si_gpw_dos_uks.inp`
  (CUTOFF 150, NGRIDS 1, MONKHORST-PACK 2 2 2, LSD, MULTIPLICITY 1, PBE,
  EPS_SCF 1e-8, `&PRINT &DOS`).
- **Run (offline only; never in ctest):**
  ```bash
  source /nobackup/proj/disk/teoroo/personal/jicli594/work/cp2k/install/env.sh
  export OMP_NUM_THREADS=4
  cd /tmp && ln -sf $CP2K_DATA_DIR/{BASIS_MOLOPT,GTH_POTENTIALS} .
  mpirun -np 1 cp2k.psmp -i si_gpw_dos_uks.inp -o si_gpw_dos_uks.out
  ```
- **Date:** 2026-08-01
- **Host:** arrhenius1 (login node; 1 MPI × OMP=4)

| Quantity | CP2K pin | Tolerance (regression) |
|----------|----------|------------------------|
| E_tot [Ha] | **−15.802416412655198** | **1e-3 Ha** |
| DOS character | nspin=2; open gap; occupied integral ≈ 16 | gap ≥ 0.1 eV; n_elec ± 1.5; dual channels |

Key log lines:

```
  *** SCF run converged in    13 steps ***
  Total energy:                                               -15.80241641265520
   Calculate DOS at iteration step                                   0
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -15.802416412655198
 CP2K                                 1  1.0    0.004    0.004    5.164    5.164
```

Note: CP2K may warn that **PDOS is not implemented for k points**; total DOS
print (`&PRINT &DOS`) still runs and writes `*.dos`. Absolute \(D(E)\) is
not compared (histogram vs Gaussian). Closed-shell M=1 energy matches the
RKS twin of `gpw-dos-si` to machine noise (dual-spin path exercised).

#### Atomiverse first-green (2026-08-01, OMP=4 Release)

| Quantity | Value |
| --- | --- |
| \(E_{\mathrm{tot}}\) | **−15.802394133257 Ha** |
| \(\lvert\Delta E\rvert\) vs CP2K | \(2.23 \times 10^{-5}\) Ha |
| gap (integer-fill VBM–CBM) | **3.953 eV** |
| \(\int^{E_{\mathrm{vbm}}} D(E)\,dE\) | **14.84** (target 16 ± 1.5; Gaussian tails) |
| per-spin \(\int D_\sigma\) | \(n_a = n_b = 7.42\) |
| nspin / n_kpts (TR-folded) | 2 / 4 |
| n_bands (AO spectrum) | 52 |
| Wall SCF+DOS | **13.648 s** |

### Dual gate

1. **Energy** vs offline CP2K twin (\(|\Delta E| \le 10^{-3}\) Ha).
2. **DOS character:** `nspin == 2`, multi-k payload (`n_kpts ≥ 2`), open gap
   ≥ 0.1 eV, dual-channel grids, \(D(E) \ge 0\) with a positive peak,
   occupied integral ≈ \(n_e\), \(\int D_\alpha + \int D_\beta \approx
   \int D\), each spin channel ≈ \(n_e/2\).

### Perf gate

| Side | Wall [s] | Notes |
|------|----------|--------|
| CP2K 2026.1 | **5.164** | 1 MPI × OMP=4, `CP2K` timer MAXIMUM |
| Atomiverse | **13.648** | Release, OMP=4, UKS SCF + Gaussian DOS |

`ratio = T_atv / T_cp2k = 13.648 / 5.164 ≈ **2.64**` (≤ 10 ✓).

`perf_exempt` = false; `within_10x` = true; fair twin only (same GTH-GPW
multi-k collinear UKS SCF job class).

### Citations

- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW.
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE.
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — MP mesh.
- CP2K Quickstep `&PRINT &DOS` / multi-k UKS MO eigenvalues (qs_dos.F).

### Provenance

- Twin input: `tools/cp2k_oracle/inputs/gpw-dos-uks/si_gpw_dos_uks.inp`
- Sibling RKS DOS: `gpw-dos-si`
- Sibling multi-k UKS energy: `gpw-hirshfeld-uks-kpoints`
- PW pattern: `cpu::pw::Dos` / `reg_dos-spin-si`

## Public spectral replay against CP2K 2026.2

On 2026-12-25, Quickstep (revision `9e9476c`) printed the records in
[cp2k.json](cp2k.json). Each record identifies its input relative to
`tools/cp2k_oracle/inputs`, SHA-256 of the actual input, version, SCF steps,
`ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]`, fractional SCF quadrature
(weight first), and where applicable `Fermi energy` in Ha. Band rows preserve
the point, spin, energies in eV and occupations. The DOS columns are energy
in Ha followed by density and occupation for each spin.

Run from the repository root with CP2K's data directory on `CP2K_DATA_DIR`
and its `BASIS_MOLOPT` and `GTH_POTENTIALS` files. Each invocation uses one
MPI rank in its own temporary directory. The two original Si DOS inputs
also request projected DOS. This version rejects that section, so the pin
script removes only the `PDOS` block in the temporary copies and flags both
records. The other archived decks are unchanged.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python3 tools/cp2k_oracle/pin_gpw_bands_dos.py --cp2k cp2k.psmp --inputs tools/cp2k_oracle/inputs
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft > native.jsonl
python3 -m benchmarks.periodic.gpw_spectra python --cpu-records native.jsonl
```

Build `atv_periodic_dft` with benchmarks, HF, PW and GPW enabled. With the matching Python extension and molpy installed, the third command
runs `atomiverse.gpw` on the same inputs and checks every output against
the native client. Both clients emit one JSON record per case. The raw
`failures` include the historical misses. Any failure in
`matched_failures` makes the command exit nonzero. Append case names to select a subset. The complete comparison includes
the discrepancies below. `si-archive-*` and `uks-archive-*` retain the archived
transverse length of 5.43/√2 Å. Matched Si cases use exactly 3.83959 Å.

To check the matched inputs separately, run both clients with the same group.

```sh
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft --group matched > matched.jsonl
python3 -m benchmarks.periodic.gpw_spectra python --group matched --cpu-records matched.jsonl
```

Repeat with `--group na-discrepancies` for `na-mesh`, `na-path`,
`na-long-path` and `na-fine-path`. Each command still fails on any missed
Na gate. Group membership depends only on the input name. The matched group
includes the tight Na paths and mesh, the fine Na mesh and the 3:1 Si mesh.
Omitting the group and case names runs every input.

### Observable and gates

Quickstep's `qs_band_structure.F` (`do_calculate_band_structure`,
`calculate_kpoints_for_bs`, `calculate_kp_orbitals`) counts intervals.
Five segments give 21 Si and 16 Na points on the original paths. The
supplemental `gpw-spectra/*-path.inp` decks with three and two intervals give
16 and 11 points, respectively. The original Na print already contains 17
bands, including the SCF added orbitals. Compare the lowest 16 for Na and
12 for Si. The mesh decks print the same fractional points as the SCF.
Use SCF weights, not path weights.

As in `qs_scf_diagonalization.F:do_general_diag_kp`, the path solves
\(H(k)C=S(k)C\epsilon\) at fixed density. `Bands::compute` uses the final
physical SCF density, forms Bloch sums with translation phases, and drops
near-null overlap directions before Hermitian diagonalization. Each spin
costs one dense solve per point, cubic in retained rank. Mesh checks use
`GpwDft::last_result()` from the same `Dos::compute` call. Compare every
printed mesh level and requested path level within 0.001 Ha absolute,
without shifting energies. Total or free energy has a separate 0.001 Ha
external gate. Preserve the historical 150 Ry Na freezes independently.
Use the Si gap and DOS gates above, including 50 meV for both spins and Γ,
and require exactly the CP2K crossing set (bands 9 and 10, one-based) at each program’s own chemical potential. The replay also checks the normalized SCF quadrature independently of the path.

In `qs_dos.F:calculate_dos_kp`, density is a normalized nearest-bin
histogram. The printed occupation sums give 16 electrons for Si (8 per
UKS channel) and 18 for Na. Compare those counts to the integral through
VBM or μ using an interpolated final trapezoid. The Gaussian curve is
\(D_s(E)=g_s\sum_{kn}w_k\exp[-(E-\epsilon_{nks})^2/(2\sigma^2)]/
(\sigma\sqrt{2\pi})\), with \(g_s=2\) for RKS and 1 for UKS,
σ = 0.025 Ha and 400 bins. Its cost is linear in bins times mesh levels.
The two curves have different normalization and cannot be compared binwise.
For future FP64 backend comparisons require identical dimensions and spin
labels and relative error at most 1e-9 with a 1e-12 absolute floor at zero.

### Unequal Si mesh weights and the VBM cutoff

For four-atom Si at Γ and (¼,¼,¼), CP2K 2026.2 (9e9476c,
Quickstep PBE, DZVP-MOLOPT-GTH, GTH-PBE-q4, 150 Ry, one grid)
prints 16 electrons for all three meshes. In
`qs_dos.F:calculate_dos_kp`, occupations accumulate in nearest bins.
That sum includes every occupied state, even at the valence edge.

To measure how much of the broadened spectrum lies below that edge, use
the 16 frozen-density levels at each point printed by
`qs_band_structure.F:do_calculate_band_structure`. Normalize the SCF
weights in the order above. For \(V=\max_k\epsilon_{k,8}\) (one-based)
and \(\sigma=0.025\) Ha, integrating each spin-paired Gaussian gives

\[
 I(x)=\sum_{kn} w_k\,\operatorname{erfc}
 \left(\frac{\epsilon_{kn}-x}{\sqrt{2}\sigma}\right).
\]

The sum takes linear time in the number of levels. Keep repeated levels.
Each level at \(V\) contributes \(w_k\), half its total weight.
For the sampled window subtract \(I(E_{\min})\) at the first grid point.
To isolate quadrature error, evaluate this difference with the same
levels as the 400-bin trapezoid and subtract it from the raw integral.

| Γ weight ratio | Occupied tails above V | Empty tails below V | CP2K levels, I(V) |
| --- | ---: | ---: | ---: |
| 3:1 | 2.197056 | 0.512971 | 14.315915 |
| 1:3 | 0.718747 | 0.136154 | 15.417406 |
| 2:3 | 1.145893 | 0.236998 | 15.091104 |

All values are in electrons. At 3:1 the archived Atomiverse levels give
14.313724 before subtracting 0.000048 below the grid. The trapezoid adds
0.008974, giving **14.322650**. Refining the grid cannot restore the
missing weight above the cutoff. The raw integral still fails the
unchanged interval [14.5, 17.5].

Run the unequal meshes through both public clients after regenerating the
CP2K pins as above.

```sh
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft si-weighted si-moderate si-changed > si.jsonl
python3 -m benchmarks.periodic.gpw_spectra python si-weighted si-moderate si-changed --cpu-records si.jsonl
```

Match the spin and fractional coordinates before comparing occupations.
From `last_result`, divide the occupied coefficient length by the full
AO row count at each point. Require eight columns each and
\(2\sum_k w_k n_k=16\) within \(10^{-12}\). Independently apply the
same bound to CP2K's weighted band occupations. Sum its already weighted
histogram column directly within \(10^{-6}\). Verify the quadrature and
uniform grid within \(10^{-12}\), including endpoints four σ beyond the
spectrum. In JSON, `cp2k_to_vbm` is the table's cumulative area and
`cp2k_window` subtracts the lower tail using CP2K's own levels. For each
point, the omitted 36 sorted levels contribute at most
\(72 w_k\Phi((V-\epsilon_{k,16})/\sigma)\) in total. Sum these bounds
as `cp2k_tail_bound`. These analytic diagnostics leave the independent
energy and level checks unchanged.

The `sampled_integral` check integrates the emitted densities by trapezoids,
interpolating the density at the VBM to clip the final panel. Require
agreement with the reported integral within \(400\epsilon_{64}\) relative
to allow for FP64 summation over the grid.

For each grid panel starting at \(a\) with width \(h\), clip
\(q=\min(h,\max(0,V-a))\). Integrating the interpolation error
\(Mx(h-x)/2\) gives \(M(hq^2/4-q^3/6)\). Bound \(M\) by the sum
of each Gaussian's maximum absolute curvature on the full panel,
\(2w_k |z^2-1|\exp(-z^2/2)/(\sqrt{2\pi}\sigma^3)\) with
\(z=(E-\epsilon)/\sigma\). Check both endpoints and enclosed
\(0,\pm\sqrt{3}\). This costs one pass over contributing panels times
levels. Allow eight FP64 rounding operations per level and bin scaled
by the full spectral mass, \(8\epsilon_{64}(104+400)104\).
Use the smaller of this summed bound and the original bound from
integrated absolute curvature. The latter multiplies the variation of
each weighted Gaussian derivative from minus infinity through the
last panel's right edge by the squared maximum spacing divided by eight.
Require the absolute `residual` between `integral` and `analytic`
to stay within `bound`.

### Frozen path and parity checks

CP2K 2026.2 uses `do_calculate_band_structure` and `calculate_kp_orbitals`
in `qs_band_structure.F` to reuse the converged potential. As in
`do_general_diag_kp` in `qs_scf_diagonalization.F`, each point solves
the generalized Hermitian problem. For a supplied frozen grid potential,
the CPU method integrates Bloch AOs and adds the fixed Hamiltonian,
`H = H0 + w χ† diag(V) χ`. The prepared canonical transform satisfies
`X† S X = I`, so the retained eigenvalues equal those of `X† H X`.
Each row keeps its original path position. For N AOs, G grid
points and rank M the cost per point is O(G N² + N² M + M³).
The basis, H0 and X persist across spins. No path density is formed.

Use the default CPU backend to save reference rows. For example,

```sh
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft si-path > si.jsonl
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft si-path --cpu-records si.jsonl
```

The second command checks repeatability. It requires one complete,
finite set of spectral records per case, including the edge pair even for
a metallic mesh. Every level, edge energy, count and grid sample must agree
within 1e-12 + 1e-9 times the absolute reference value. Spin labels and
path edge indices must match exactly.

### External records and limits

Every JSON line lists all `failures`. The subset `historical_failures`
contains only the original 150 Ry Na energy and levels, ordinary-screening
600 Ry path levels and 3:1 Si integral when those checks fail. The process
exit code reflects `matched_failures`. All Na energy and level failures count.
Only the raw 3:1 Si integral is diagnostic. Its weighted electron count and
analytic finite-window checks remain mandatory.


| CP2K 2026.2 input | Printed energy (Ha) | Printed μ (Ha) |
| --- | ---: | ---: |
| gpw-bands-si.inp | -15.802416412655166 | fixed |
| gpw-spectra/uks-mesh.inp | -15.802416412655205 | fixed |
| gpw-spectra/na-path.inp | -92.76606171457482 | 0.05447818578681 |
| gpw-spectra/na-tight-path.inp | -95.27181198852195 | 0.05273436851497 |
| gpw-spectra/na-tight-mesh.inp | -95.27180739302489 | 0.05273405232824 |

* Si passes the two path lengths, both spin settings and the standard mesh.
  At Γ and (¼,¼,¼), `si-weighted` uses 1:3 and `si-moderate` uses 2:3.
  Both pass. Comparing the latter to the former must reject energy and levels.
  The additional 3:1 `si-changed` case passes energy and levels but integrates
  to 14.32 electrons, below 14.5. Gaussian tails above VBM matter at high Γ weight.

### Sodium screening and the historical baseline

At revision `d879d8cb5`, run the Python client above for `na-long-path`,
`na-mesh` and `na-fine-path`. Sampling the local potential on the grid
misses the 150 Ry energy by 0.640 Ha and levels by up to 0.031 Ha. The
600 Ry path still misses by 0.0108 Ha. The separate 150 Ry grid-sampled run reports `grid_energy_ha`. Its gate
`historical_freeze` retains the old −92.126330608378 Ha comparison within
0.001 Ha on paths and 0.0001 Ha on meshes. Its interval is disjoint from
the external energy gate. Both gates must pass on their respective configurations.

For `na-fine-mesh`, `na-tight-path`, `na-tight-long-path` and `na-tight-mesh`,
the benchmark also prints a separate 600 Ry `-grid` record. Both treatments
must pass the full comparison against the same CP2K pin and tolerances.

The analytic Na comparison against CP2K sets `local_pp_on_grid=False`. Integrate the compact GTH
short-range term analytically at a fixed ion with image phase
\(\exp[2\pi i k\cdot(T_b-T_a)]\). For overlap, kinetic and pseudopotential
images use the shell support at \(\sqrt{\epsilon_{default}}\) following
CP2K 2026.2 `qs_interactions.F:init_interaction_radii_orb_basis`.
For products centered at P, expand the radial envelope
\((r+|P-A|)^i(r+|P-B|)^j\) over the shell. Use the largest outer root of
\(K c_n r^n e^{-p r^2}=\epsilon_{default}\) for its coefficients, Gaussian
prefactor K and combined exponent p. This follows
`task_list_methods.F:compute_pgf_properties` and
`ao_util.F:exp_radius_very_extended`. The same windows apply in both
directions of the density and potential contraction.

Periodic translation gives \(V_{ab}(T)=V_{ba}(-T)\). Combine the two density
weights and scatter the potential to both blocks once per distinct pair.
Keep the ordered tasks for center derivatives. Grid work scales with the
sum of retained window volumes. Integrate the converged potential once
per spin and fold the blocks at each path point, costing
\(O(N_k N_T N_{AO}^2)\) before diagonalization.

`na-fine-long-path.inp` changes only the original path cutoff to 600 Ry.
Both cutoffs use `EPS_DEFAULT 1e-7` for the two path lengths and mesh.
The `na-tight-*` cases at 1e-12 are separate sensitivity controls.
