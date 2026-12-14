# pw/pbe-family

Archived oracle record: periodic plane-wave PBEsol / revPBE / RPBE compared with
the actual output of an independent Quantum ESPRESSO run. The pins in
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

## PW86PBE and matched PBE controls

The four additional Γ inputs copy the Si₂ and skew H₃ RPBE decks above.
Only `input_dft` changes. The explicit grids are 40³ and 72³, respectively.
Run with one MPI rank, four OpenMP threads and one OpenBLAS thread.
The finite-temperature total already includes −TS.

Set `ATV_BENCH_PERIODIC` to the absolute path of the built
`atv_periodic_dft` in a fresh source copy in the compute job.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 tools/qe_oracle/inputs/pw-pw86pbe/capture.py --pw /usr/local/bin/pw.x \
  --inputs regressions/pw/pbe-family/qe-inputs \
  --cases si2-rks-pw86pbe h3-uks-pw86pbe si2-rks-pbe h3-uks-pbe \
  --output "$JOB/pw-pw86pbe-pins.json"
python3 regressions/pw/pbe-family/check_pw86pbe.py "$JOB/pw-pw86pbe-pins.json"
```

Wall time covers adapter preparation, process startup, SCF, derivatives,
output parsing and cleanup in fresh directories. Each PW86PBE participant
gets one warmup and three measured samples. Report the median. Each PBE
control gets one sample. Every sample must pass the three absolute gates
above. PW86PBE minus PBE must exceed 2e−5 Ha in magnitude in QE, agree
in sign and match within 2e−5 Ha, the sum of the two energy bounds.

### Exchange and derivatives

QE tag `qe-7.6`, commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`,
defines PW86PBE in `XClib/qe_dft_list.f90` as (1,4,21,4,0,0).
`XClib/qe_drivers_gga.f90` dispatches `gcxc` and `gcx_spin` to
`XClib/qe_funct_exch_gga.f90:PW86` and retains `pbec` or `pbec_spin`.
Exchange ID 13 is revised PW86.

For unpolarized density n in atomic units, set A = −0.738558766382022,
C = 6.18733545256027, g = |∇n|² and t = g/(C² n^(8/3)). With
P = 1 + t(1.296 + t(14 + 0.2t)), F = P^(1/15) and
D = (F/P)(1.296 + 28t + 0.6t²)/15, the full exchange density and derivatives are

- e = A n^(4/3) F
- ∂e/∂n = (4A/3) n^(1/3) (F − 2tD)
- ∂e/∂g = A D/(C² n^(4/3))

This includes Slater exchange once. Differentiation in t avoids division
by |∇n|. Spin σ contributes e(2nσ,4gσσ)/2, with derivatives e_n and 2e_g.
Only correlation contributes to the mixed derivative. The spin correction
is masked at nσ ≤ 1e−10 or |∇nσ| ≤ 1e−10, retaining the local term. Identical
channels reuse exchange. Each distinct channel costs one fractional power
and constant scalar storage per grid point.

As in `PW/src/gradcorr.f90:gradcorr`, spectral differentiation constructs
hσ = 2f_gσσ ∇nσ + f_gαβ ∇n_other and vσ = f_nσ − div hσ.
The strain derivative combines (Vtxc − Exc)/Ω with the grid average of
Σσ hσ,i ∂j nσ, as in `PW/src/stress.f90` and
`PW/src/stres_gradcorr.f90:stres_gradcorr`. The local law is O(N) on N
grid points and the spectral operations remain O(N log N). The joint
force and stress call shares the final bands and ionic sum from one SCF.

### Live QE 7.6 pins, 2026-12-14

Tack job `c-5028e70d-35d`, image
`harbor.will/personal-lijichen/molq-atomiverse-autodev@sha256:b8608178b8f0332f7e8284db0bc499031d0c14758fceeedce18873dbb1eeb020`.
The SHA256 of `/usr/local/bin/pw.x` was
`0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21`.
The following excerpts retain the total force table and the three physical
stress rows, omitting the later per-term forces. Converted values use Ha,
Ha/Bohr and eV/Å³ in xx, yy, zz, xy, xz, yz order. The PW86PBE minus PBE
Mermin shifts are −0.017399425 Ha for Si₂ and −0.008578015 Ha for H₃.

#### si2-rks-pw86pbe

- `input.in` SHA256 `2a102b09f9a1249ef686b967e00b87084044e91b9a81d9ded8338f81ea231453`
- `Si_GTH_PBE_q4.gth` SHA256 `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8`
- `si2-rks-pw86pbe.out` SHA256 `d47205273c435fddfc0f7d58c773c5343c0a84559242ffe19c230b8c3b334d26`

```text
     Exchange-correlation= PW86PBE
                           (   1   4  21   4   0   0   0)
!    total energy              =     -15.28622771 Ry
     smearing contrib. (-TS)   =      -0.06834986 Ry
     convergence has been achieved in  21 iterations
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.03365106    0.04093508    0.03616365
     atom    2 type  1   force =    -0.03365106   -0.04093508   -0.03616365
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -21.79
  -0.00017065  -0.00007177  -0.00005971          -25.10      -10.56       -8.78
  -0.00007177  -0.00014462  -0.00005837          -10.56      -21.27       -8.59
  -0.00005971  -0.00005837  -0.00012910           -8.78       -8.59      -18.99
```

- Energy -7.643113855
- Forces `[[0.01682553, 0.02046754, 0.018081825], [-0.01682553, -0.02046754, -0.018081825]]`
- Stress `[-0.015668360846060166, -0.013278396399397723, -0.011853415676685422, -0.0065896176848622215, -0.005482319520177278, -0.0053592863907678395]`

#### h3-uks-pw86pbe

- `input.in` SHA256 `24aa1424d67c54c6dbaf731616e0e7224c95263ed5c2871df15c810478942415`
- `H_GTH_PBE_q1.gth` SHA256 `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916`
- `h3-uks-pw86pbe.out` SHA256 `233bfa0b362df7242e0696d1efd581627efb5eefa91cc2953fef8ee9bf4a1c23`

```text
     Exchange-correlation= PW86PBE
                           (   1   4  21   4   0   0   0)
!    total energy              =      -2.93591433 Ry
     smearing contrib. (-TS)   =      -0.00346415 Ry
     total magnetization       =     0.99 Bohr mag/cell
     convergence has been achieved in  14 iterations
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =    -0.05217248   -0.07843967   -0.05922002
     atom    2 type  1   force =     0.01101208    0.03099141    0.02677520
     atom    3 type  1   force =     0.04116040    0.04744827    0.03244482
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -42.74
  -0.00054165   0.00016748   0.00006778          -79.68       24.64        9.97
   0.00016748   0.00015801   0.00024173           24.64       23.24       35.56
   0.00006778   0.00024173  -0.00048796            9.97       35.56      -71.78
```

- Energy -1.467957165
- Forces `[[-0.02608624, -0.039219835, -0.02961001], [0.00550604, 0.015495705, 0.0133876], [0.0205802, 0.023724135, 0.01622241]]`
- Stress `[-0.04973201085419565, 0.014507809535809945, -0.04480242225867869, 0.01537730486081545, 0.006223272769680387, 0.02219462565085335]`

#### si2-rks-pbe

- `input.in` SHA256 `b912ed416e4957ecc6cfb69872bb35cfabfbac7518995823104aa197b830887e`
- `Si_GTH_PBE_q4.gth` SHA256 `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8`
- `si2-rks-pbe.out` SHA256 `e91999e009cde3604ee71b53d1ac212c150ee78f0bd76025d37a04749ce5a5d0`

```text
     Exchange-correlation= PBE
                           (   1   4   3   4   0   0   0)
!    total energy              =     -15.25142886 Ry
     smearing contrib. (-TS)   =      -0.06848906 Ry
     convergence has been achieved in  35 iterations
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.03584083    0.04163713    0.03671977
     atom    2 type  1   force =    -0.03584083   -0.04163713   -0.03671977
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -21.64
  -0.00017083  -0.00007524  -0.00006266          -25.13      -11.07       -9.22
  -0.00007524  -0.00014307  -0.00005922          -11.07      -21.05       -8.71
  -0.00006266  -0.00005922  -0.00012744           -9.22       -8.71      -18.75
```

- Energy -7.62571443
- Forces `[[0.017920415, 0.020818565, 0.018359885], [-0.017920415, -0.020818565, -0.018359885]]`
- Stress `[-0.015684887684339045, -0.013136081958662924, -0.011701001501446867, -0.006908218400571737, -0.005753176036414474, -0.005437329793751439]`

#### h3-uks-pbe

- `input.in` SHA256 `b50921eebcdf24e35852380d8c56912d74468ba57aa8137e9724611af020d056`
- `H_GTH_PBE_q1.gth` SHA256 `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916`
- `h3-uks-pbe.out` SHA256 `a8caa03cbb63c7d50d4c0bfc90ec38121da42f634375394a7f464186fb82c557`

```text
     Exchange-correlation= PBE
                           (   1   4   3   4   0   0   0)
!    total energy              =      -2.91875830 Ry
     smearing contrib. (-TS)   =      -0.00388677 Ry
     total magnetization       =     0.99 Bohr mag/cell
     convergence has been achieved in  14 iterations
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =    -0.05202436   -0.07816382   -0.05906588
     atom    2 type  1   force =     0.01195374    0.02953836    0.02564423
     atom    3 type  1   force =     0.04007062    0.04862546    0.03342165
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -41.22
  -0.00053214   0.00016447   0.00006566          -78.28       24.19        9.66
   0.00016447   0.00016675   0.00024173           24.19       24.53       35.56
   0.00006566   0.00024173  -0.00047522            9.66       35.56      -69.91
```

- Energy -1.45937915
- Forces `[[-0.02601218, -0.03908191, -0.02953294], [0.00597687, 0.01476918, 0.012822115], [0.02003531, 0.02431273, 0.016710825]]`
- Stress `[-0.048858842898461506, 0.015310279350017771, -0.043632689371606866, 0.015100939398485296, 0.00602862334106247, 0.02219462565085335]`
