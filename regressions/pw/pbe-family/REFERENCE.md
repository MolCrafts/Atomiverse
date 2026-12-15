# pw/pbe-family

Archived oracle record: periodic plane-wave PBEsol / revPBE / RPBE / PW86PBE /
PBE compared with the actual output of an independent Quantum ESPRESSO run. The pins in
`qe_pins.h` were parsed from QE's own stdout, never generated from Atomiverse.

## pbe-family-qe — Si₂ RKS and H₃ UKS against QE 7.6

### Method

Public `cpu::pw::PW` (and `cuda::pw::PW` when built with CUDA) with
`XCType::PBEsol`, `RevPBE` or `RPBE`, analytic GTH pseudopotentials,
Fermi–Dirac smearing of width 0.02 Ry, Γ only. Each case runs `forces()` and
then `stress()` at the same geometry.

| Case | System | Cell | Cutoff (Ry) | Spin |
| ---- | ------ | ---- | ----------- | ---- |
| `si2-rks-{pbesol,revpbe,rpbe}` | Si₂, GTH-PBE-q4 | cubic 6 Å | 12 / 48 | restricted, 6 bands |
| `h3-uks-{pbesol,revpbe,rpbe}` | H₃, GTH-PBE-q1 | skew cell (4.2, .3, .2 / 4, .1 / 3.8 Å) | 6 / 24 | collinear doublet, initial magnetization 1/3, 5 bands |

The same GTH-PBE pseudopotentials are used unchanged across the three XC
variants; this compares one Hamiltonian across programs and makes no claim of
pseudopotential transferability. QE's `input_dft` overrides the XC stated in the
pseudopotential, and the printed XC label of every run matched the requested
variant.

### Oracle

| Item | Value |
| ---- | ----- |
| Engine | Quantum ESPRESSO 7.6 (`pw.x`, EasyBuild `QuantumESPRESSO/7.6-gmpflf-2026.03`) |
| Binary SHA256 | `5e03776776ed71bf3f6e1cc01f46a8216a680a0179eaf41fdb3a8e99d6f89f5b` |
| Captured | 2026-10-27, one `srun` step per run, 4 OpenMP threads, single-threaded BLAS |
| Inputs | `qe-inputs/<case>/input.in` and the `.gth` file beside it, exactly as run |

Compared quantities and conversions:

- **Energy:** the finite-temperature Mermin free energy including QE's printed
  entropy term, in Ha (QE Ry / 2).
- **Forces:** every Cartesian ionic-force component, Ha/Bohr.
- **Stress:** all six physical components, compression-positive
  σ = −∂E/∂ε / Ω; QE prints Ry/Bohr³, divided by 2. Public `kStress` is the
  extensive virial σΩ in eV; `stress()` returns eV/Å³.

### Gates

| Quantity | Tolerance |
| -------- | --------- |
| Energy | 1e−5 Ha |
| Force, per component | 1e−4 Ha/Bohr (the force pin must exceed 1e−3 Ha/Bohr) |
| Stress, per component | 2e−3 eV/Å³ |
| Public energy publication | `kEnergy` = energy (Ry) × QE's Rydberg-to-eV constant, 1e−9 |
| Occupied electrons | 8 (Si₂) / 3 (H₃), 1e−8; Mermin entropy term < −1e−5 |
| Spin | \|magnetization\| > 0.1 for H₃ |

The energy publication uses QE's documented Rydberg-to-eV conversion while
forces and stress use the core unit conversion; mixing the two constants
produces a false sub-micro-eV publication failure.

### Status

Last checked 2026-11-05 on CPU (Apple M4): all six pins pass, energy within
1.5e−6 Ha, forces within 1.1e−5 Ha/Bohr, stress within 1.2e−5 eV/Å³. The CUDA
backend has not been rechecked against this archive.

### References

- QE 7.6 XC dispatch: <https://github.com/QEF/q-e/blob/qe-7.6/Modules/funct.f90>
- Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.

## PW86PBE and PBE against QE 7.6

### Method

The same harness, decks and gates as above with `XCType::PW86PBE` and
`XCType::PBE` (`functional` 3 and 4 in `qe_pins.h`). The four inputs copy the
RPBE decks; only `input_dft` changes (`pw86pbe` or `pbe`). PBE is the matched
control, so the PW86PBE − PBE shift isolates the exchange law.

| Case | `input_dft` | QE XC report |
| ---- | ----------- | ------------ |
| `si2-rks-pw86pbe`, `h3-uks-pw86pbe` | `pw86pbe` | `PW86PBE ( 1 4 21 4 0 0 0)` |
| `si2-rks-pbe`, `h3-uks-pbe` | `pbe` | `PBE ( 1 4 3 4 0 0 0)` |

### Oracle

| Item | Value |
| ---- | ----- |
| Engine | Quantum ESPRESSO 7.6 `pw.x`, tag `qe-7.6`, commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd` |
| Binary SHA256 | `0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21` |
| Run | one MPI rank, 4 OpenMP threads, one OpenBLAS thread |
| Inputs and outputs | `qe-inputs/<case>/input.in`, the `.gth` beside it, and QE's stdout as `qe-inputs/<case>/qe.out` |

| File | SHA256 |
| ---- | ------ |
| `si2-rks-pw86pbe/input.in` | `2a102b09f9a1249ef686b967e00b87084044e91b9a81d9ded8338f81ea231453` |
| `si2-rks-pw86pbe/qe.out` | `310dc1f5c6260e56beda89888737e7449cc074e1bbdada6e3b5b5b2d8aba5fdc` |
| `h3-uks-pw86pbe/input.in` | `24aa1424d67c54c6dbaf731616e0e7224c95263ed5c2871df15c810478942415` |
| `h3-uks-pw86pbe/qe.out` | `3d76b4b7ff3b88b6baf28d01e4697d2db6fcef35c16c175c7065b3b3b2ee736b` |
| `si2-rks-pbe/input.in` | `b912ed416e4957ecc6cfb69872bb35cfabfbac7518995823104aa197b830887e` |
| `si2-rks-pbe/qe.out` | `65da73214d85430a2fa6ab4b6537298bc5ee1e684fed931991816dd874093647` |
| `h3-uks-pbe/input.in` | `b50921eebcdf24e35852380d8c56912d74468ba57aa8137e9724611af020d056` |
| `h3-uks-pbe/qe.out` | `2eb7561618e712798d7c3388a2643ccc026cdbb0013c9ede717894b0df3ad5ac` |
| `Si_GTH_PBE_q4.gth` | `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8` |
| `H_GTH_PBE_q1.gth` | `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916` |

QE prints the start date and wall times, so every capture has a new output
hash; the pins come from the archived `qe.out` above.

Capture (writes `qe.out` beside each input, then prints the `qe_pins.h`
entries and hashes):

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 tools/qe_oracle/pin_pbe_family.py run --pw /usr/local/bin/pw.x \
  --inputs regressions/pw/pbe-family/qe-inputs \
  si2-rks-pw86pbe h3-uks-pw86pbe si2-rks-pbe h3-uks-pbe
```

`pins` instead of `run` re-parses the archived outputs without running QE.

### Output excerpts

Final total energy and entropy term (Ry), total forces (Ry/Bohr) and the
total stress (Ry/Bohr³), as printed:

```text
si2-rks-pw86pbe
!    total energy              =     -15.28622771 Ry
     smearing contrib. (-TS)   =      -0.06834986 Ry
     atom    1 type  1   force =     0.03365106    0.04093508    0.03616365
     atom    2 type  1   force =    -0.03365106   -0.04093508   -0.03616365
  -0.00017065  -0.00007177  -0.00005971
  -0.00007177  -0.00014462  -0.00005837
  -0.00005971  -0.00005837  -0.00012910

h3-uks-pw86pbe
!    total energy              =      -2.93591433 Ry
     smearing contrib. (-TS)   =      -0.00346415 Ry
     total magnetization       =     0.99 Bohr mag/cell
     atom    1 type  1   force =    -0.05217248   -0.07843967   -0.05922002
     atom    2 type  1   force =     0.01101208    0.03099141    0.02677520
     atom    3 type  1   force =     0.04116040    0.04744827    0.03244482
  -0.00054165   0.00016748   0.00006778
   0.00016748   0.00015801   0.00024173
   0.00006778   0.00024173  -0.00048796

si2-rks-pbe
!    total energy              =     -15.25142886 Ry
     smearing contrib. (-TS)   =      -0.06848906 Ry
     atom    1 type  1   force =     0.03584083    0.04163713    0.03671977
     atom    2 type  1   force =    -0.03584083   -0.04163713   -0.03671977
  -0.00017083  -0.00007524  -0.00006266
  -0.00007524  -0.00014307  -0.00005922
  -0.00006266  -0.00005922  -0.00012744

h3-uks-pbe
!    total energy              =      -2.91875830 Ry
     smearing contrib. (-TS)   =      -0.00388677 Ry
     total magnetization       =     0.99 Bohr mag/cell
     atom    1 type  1   force =    -0.05202436   -0.07816382   -0.05906587
     atom    2 type  1   force =     0.01195374    0.02953836    0.02564423
     atom    3 type  1   force =     0.04007062    0.04862546    0.03342165
  -0.00053214   0.00016447   0.00006566
   0.00016447   0.00016675   0.00024173
   0.00006566   0.00024173  -0.00047522
```

The pins halve these values (Ha, Ha/Bohr, Ha/Bohr³). The QE PW86PBE − PBE
Mermin shifts are −0.017399425 Ha (Si₂) and −0.008578015 Ha (H₃).

### PW86 exchange

QE 7.6 `XClib/qe_dft_list.f90` defines PW86PBE as IDs (1, 4, 21, 4, 0, 0):
Slater exchange, PW correlation, gradient exchange 21 and PBE gradient
correlation. `XClib/qe_drivers_gga.f90` dispatches `gcxc` and `gcx_spin` to
`XClib/qe_funct_exch_gga.f90:pw86`.

For unpolarized density n (atomic units), A = −0.738558766382022,
C = 6.18733545256027 = 2(3π²)^{1/3}, g = |∇n|² and t = g/(C² n^{8/3}).
With P = 1 + t(1.296 + t(14 + 0.2t)), F = P^{1/15} and
D = (F/P)(1.296 + 28t + 0.6t²)/15:

- e = A n^{4/3} F
- ∂e/∂n = (4A/3) n^{1/3} (F − 2tD)
- ∂e/∂g = A D/(C² n^{4/3})

Spin channel σ contributes e(2n_σ, 4g_σσ)/2, with derivatives e_n and 2e_g.
As in `gcx_spin`, the gradient part is dropped for n_σ ≤ 1e−10 or
|∇n_σ| ≤ 1e−10, keeping Slater exchange. The potential and the strain
derivative follow `PW/src/gradcorr.f90` and `PW/src/stres_gradcorr.f90`.

### References

- J. P. Perdew and W. Yue, *Phys. Rev. B* **33**, 8800 (1986) — PW86 exchange.
- QE 7.6: <https://github.com/QEF/q-e/tree/qe-7.6/XClib>
