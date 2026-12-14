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

For a joint CPU and CUDA run, use the CUDA-enabled executable for both
participants. Set `ATV_BENCH_PERIODIC_CUDA="$ATV_BENCH_PERIODIC"` in the
environment and append `--cuda` to the checker command. The checker compares
each CUDA sample with both the CPU result and the live QE result, including
all Cartesian forces and all six Voigt components.

Wall time covers adapter preparation, process startup, SCF, derivatives,
output parsing and cleanup in fresh directories. Each PW86PBE participant
gets one warmup and three measured samples. Report the median. Each PBE
control gets one sample. Every sample must pass the three absolute gates
above. The final QE PW86PBE report must include numeric IDs, allowing a
trailing zero. The QE shift PW86PBE minus PBE must be below −2e−5 Ha.
Both participants must reproduce its sign and agree within 2e−5 Ha,
the sum of the two energy bounds.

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

### CPU work distribution

Tack profile `c-106c10f4-823` measured 7.976 s for the Si₂ participant
before CPU optimization. The 23 restricted XC calls took 3.536 s.
The 256 Davidson sweeps took 2.298 s, including 1.642 s for subspace
work and 0.654 s for 1840 Hamiltonian applications. Complex FFTs took
0.547 s. The final derivative phase took 1.798 s and overlaps these counts.

The CPU partitions large XC grids into 64 contiguous ranges. A worker
accumulates compensated energy and six virial entries while writing the
potential and flux. Combining partials in range order makes the reduction
independent of the thread count. For M modes, S subspace vectors and b
new vectors, the projected matrix only needs the columns V† H V_new.
The old block is unchanged at fixed H and the remaining rows follow by
Hermitian symmetry. This costs O(M S b) per expansion instead of O(M S²).
Independent H applications reuse one aligned complex grid per worker and
execute the same FFTW plans. The solver retains the residual tolerances,
two orthogonalization passes and iteration limit.

### CUDA evaluation

The launch selects the original PW86 law before processing the grid. Each
thread evaluates one double-precision point and replaces its three gradient
components per spin with the corresponding flux. The density workspace
stores Cartesian fields as contiguous planes. Per spin, a batch of three
inverse cuFFT transforms evaluates iGρ. A single forward batch transforms
the three fluxes and the local potential. For the unnormalized forward
transform F on N points, the device gathers

    Vσ(G) = [F(f_nσ)(G) − i G · F(hσ)(G)] / N.

This is the Fourier projection of QE’s `gradcorr` potential above. The
inverse and forward transforms of the divergence cancel on every retained
mode. The result saves one inverse FFT per spin and avoids a real-space
subtraction. A signed offset table maps each of M modes to its stored
half-spectrum entry. Only h ≥ 0 writes gradients. For h < 0 the gather
conjugates all four coefficients before applying the physical G vector.
Both partners on the h = 0 plane have their own slots. The origin is real.

For the spin double-counting integral, Parseval gives
Ω Σσ,G Re[ρσ(G)* Vσ(G)]. The full sphere already includes both signs,
so an interleaved real dot product needs no extra factor of two. The
density has no coefficients outside that sphere, even when it rings
negative in real space. Two stream-bound plans share four half-spectra
across spins. Per spin the work is O(N log N + M) with O(N + M) storage.

The frozen XC virial retains the input gradients for contraction. Its
mixed term is proportional to ∇nα ⊗ ∇nβ + ∇nβ ⊗ ∇nα, so the six independent
entries determine the full symmetric tensor. Fixed-size CUB block
reductions accumulate energy and tensor partials and finish them on device.
For Γ Fermi–Dirac UKS, the SCF saves the first spin’s Ritz vectors and
accumulates the second spin before restoring the first. This avoids a
second pair of solves at each iteration. At the final density, solve both
spin Hamiltonians once and find one μ from Σᵢσ fᵢσ = N. Reconstruct
nσ(r) = Σᵢ fᵢσ |ψᵢσ(r)|² including the Fermi tails. At stationarity the
occupation contribution to the Mermin derivative is μ Σᵢσ δfᵢσ = 0.
Contract the explicit kinetic, Hartree, local, nonlocal, ionic and XC strain
derivatives once. For B bands and M Fourier modes per spin the saved
coefficients cost O(BM), and the density transforms cost O(B N log N).
The checker rejects any numerical stress call and requires two final
spin solves and one joint fill on H₃.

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

### A100 verification, 2026-12-14

Tack job `c-853991d2-1f8` completed on Lavas with the image above.
The [fresh capture](pw-pw86pbe-pins.json) includes the input, output and
executable hashes. Both participants used the same CUDA-enabled executable.
Every live QE repeat reproduced the captured observables. All participants
used one rank, four OpenMP threads and one OpenBLAS thread. All 184 scoped
CTest cases and the adapter unit passed. The 20 Davidson and XCBuilder
checks also passed with four threads. Removing the gradient mask and
allowing a name-only QE report each caused its designated unit to fail.

Maximum absolute errors over all samples and coordinates, rounded up.
The columns use Ha, Ha/Bohr and eV/Å³ respectively. Each stress comparison
covers xx, yy, zz, xy, xz and yz. No numerical stress call was used.

| Deck | Comparison | Mermin energy | Force | Stress |
|---|---|---:|---:|---:|
| Si₂ PBE | CPU vs QE | 1.130e-6 | 5.933e-6 | 3.996e-7 |
| Si₂ PBE | CUDA vs QE | 1.130e-6 | 5.942e-6 | 3.927e-7 |
| Si₂ PBE | CUDA vs CPU | 4.295e-10 | 8.536e-9 | 1.373e-8 |
| Si₂ PW86PBE | CPU vs QE | 1.401e-6 | 6.243e-6 | 1.045e-6 |
| Si₂ PW86PBE | CUDA vs QE | 1.404e-6 | 6.243e-6 | 1.055e-6 |
| Si₂ PW86PBE | CUDA vs CPU | 2.369e-9 | 7.026e-9 | 1.305e-8 |
| H₃ PBE | CPU vs QE | 1.270e-7 | 9.161e-7 | 1.189e-5 |
| H₃ PBE | CUDA vs QE | 1.192e-7 | 9.127e-7 | 1.187e-5 |
| H₃ PBE | CUDA vs CPU | 7.770e-9 | 1.123e-8 | 2.744e-8 |
| H₃ PW86PBE | CPU vs QE | 1.380e-7 | 1.452e-6 | 1.162e-5 |
| H₃ PW86PBE | CUDA vs QE | 1.344e-7 | 1.455e-6 | 1.159e-5 |
| H₃ PW86PBE | CUDA vs CPU | 3.618e-9 | 1.386e-8 | 3.408e-8 |

PW86PBE minus PBE shifts in Ha, in QE, CPU and CUDA order, were
−0.017399425, −0.017399153 and −0.017399151 for Si₂ and
−0.008578015, −0.008578004 and −0.008578000 for H₃.
The PBE controls took 35, 22 and 22 iterations for Si₂ and 14, 20 and 20
for H₃ in the same order.

| PW86PBE | Participant | Iterations | Warmup (s) | Three measured runs (s) | Median (s) |
|---|---|---:|---:|---|---:|
| Si₂ | QE | 21 | 3.7437 | 3.7700, 3.8064, 3.8135 | 3.8064 |
| Si₂ | CPU | 21 | 4.7143 | 4.7145, 4.6914, 4.7003 | 4.7003 |
| Si₂ | CUDA | 20 | 2.7633 | 2.7414, 2.7399, 2.7288 | 2.7399 |
| H₃ | QE | 14 | 6.3256 | 6.1245, 6.1851, 6.5850 | 6.1851 |
| H₃ | CPU | 20 | 0.8138 | 0.8155, 0.8264, 0.8174 | 0.8174 |
| H₃ | CUDA | 20 | 1.1196 | 1.1335, 1.0892, 1.1139 | 1.1139 |

For Si₂, CPU was 1.23x slower than QE. CUDA was 1.39x faster than QE
and 1.72x faster than CPU. For H₃, CPU was 7.57x faster than QE.
CUDA was 5.55x faster than QE and 1.36x slower than CPU.
At these CPU medians the CUDA ceilings are 2.3502 s and 0.4087 s.
The Si₂ CPU ceiling against QE is 3.1720 s.

### Direct CUDA projection check, 2026-12-14

Tack job `c-625192c0-c9f` on A100 passed six DeviceDensity tests.
Disabling conjugation for negative h in the private job copy caused
`ExchangeCorrelationProjectsPhasedPw86PbeModes` to fail. Fresh QE 7.6
captures and the matched PBE controls passed the same checker. The
PW86PBE CUDA maximum absolute errors below cover the Mermin energy,
every force coordinate and all six stress components.

| Deck | Reference | Energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
|---|---|---:|---:|---:|
| Si₂ | QE | 1.404e-6 | 6.243e-6 | 1.055e-6 |
| Si₂ | CPU | 2.369e-9 | 7.026e-9 | 1.305e-8 |
| H₃ | QE | 1.344e-7 | 1.455e-6 | 1.159e-5 |
| H₃ | CPU | 3.618e-9 | 1.386e-8 | 3.408e-8 |

Same-job medians after one warmup and three measured runs used one rank,
four OpenMP threads and one OpenBLAS thread.

| Deck | QE (s) | CPU (s) | CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
|---|---:|---:|---:|---|---|---|
| Si₂ | 3.7254 | 4.6827 | 2.8242 | 1.26x slower than QE | 1.32x faster than QE | 1.66x faster than CPU |
| H₃ | 6.1132 | 0.8195 | 1.2207 | 7.46x faster than QE | 5.01x faster than QE | 1.49x slower than CPU |

Neither deck meets the CUDA speed target. The direct projection runs
asynchronously on the density stream. Davidson eigenvalue readback,
Pulay mixing and convergence checks still involve the host.

### CUDA Davidson restart, 2026-12-14

A100 job `c-38665490-ff4` timed the unchanged executable, then replayed
both decks with stream events in a disposable build. The Si₂ replay took
261 Davidson rounds in 21 solves. The H₃ replay took 311 rounds in 42
solves. Aggregate times in ms include first-use library overhead and
host launch gaps between events.

| Deck | H applications | Projection | Eigensolve and readback | Ritz rotation and expansion |
|---|---:|---:|---:|---:|
| Si₂ | 132.5 | 16.7 | 321.4 | 217.8 |
| H₃ | 73.6 | 42.5 | 214.6 | 184.5 |

The reference is QE 7.6 `PW/src/c_bands.f90` (`c_bands`) and
`KS_Solvers/Davidson/cegterg.f90` (`cegterg`). For Γ-point Fermi–Dirac
SCF with analytic derivatives, CUDA retains the previous orthonormal
Ritz columns separately for each spin. The first solve uses the geometry
seed. At iteration j + 1 the starting basis is V = Ψⱼ and the solver
forms W = H[ρⱼ₊₁]V anew. It diagonalizes V†W, rotates both V and W by
the eigenvectors X and expands with the preconditioned residual
WX − VXε. This preserves the current Hamiltonian and the original
residual test. The independent final derivative sweep still starts from
the geometry seed and certifies the resulting states.

The device cache costs O(Nspin Nbands NG) complex numbers and a
device copy of O(Nbands NG) per channel. Each avoided expansion saves
Hamiltonian applications, O(NG S²) projection and O(S³) diagonalization
for subspace dimension S. The joint Fermi fill, entropy, force and
strain contractions are unchanged.

Job `c-7f504359-e52` passed 70 scoped tests, the Python adapter test and
the live QE 7.6 comparisons including PBE controls. Job `c-dad22fbe-d48`
passed the libxc check. In `c-e20833cc-b22`, deliberately saving both
spins to slot zero failed the new unit test, then all eight band solver
tests passed after restoration. The cache now rejects an unwritten
slot instead of reading uninitialized device memory.

One rank, four OpenMP threads, one OpenBLAS thread, one warmup and
three measured samples per PW86PBE deck. All columns are medians in
seconds. QE and CPU ran alongside the updated CUDA path in the same job.

| Deck | CUDA before | CUDA after | CPU | QE | CUDA vs CPU | CUDA vs QE |
|---|---:|---:|---:|---:|---|---|
| Si₂ | 2.7437 | 2.4285 | 4.7393 | 3.8650 | 1.95x faster than CPU | 1.59x faster than QE |
| H₃ | 1.0841 | 0.8781 | 0.8179 | 6.3228 | 1.07x slower than CPU | 7.20x faster than QE |

Summing the two CUDA times at each repeat, the best fell from 3.7874 s
to 3.2944 s and the median from 3.8278 s to 3.3071 s. Neither deck
meets the CUDA target of 2.00x faster than CPU. Across all four decks
the maximum absolute CUDA errors against QE were below 1.421e−6 Ha
including −TS, 6.499e−6 Ha/Bohr over all force components and
1.187e−5 eV/Å³ over all six stresses. Against CPU the corresponding
bounds were 2.610e−8, 5.655e−7 and 9.933e−8 in the same units.

### CUDA radial tables for analytic derivatives, 2026-12-14

A100 job `c-86ed49e4-190` timed setup stages in a disposable build.
On the warm Si₂ call, preparing the local and projector tables took
0.741 s and 0.215 s of 2.433 s. H₃ took 0.077 s for the local table
and had no projector work. In a separate replay in `c-77f6040a-f55`,
all Davidson rounds together took about 0.370 s and 0.283 s respectively.

QE 7.6 [`gshells`](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/Modules/recvec.f90)
groups reciprocal vectors by length. [`stres_loc`](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/PW/src/stres_loc.f90)
calls `dvloc_of_g` on shells and indexes the derivative by `igtongl`.
During CUDA Γ workspace setup, consecutive modes with exactly equal
computed radii share the same radial quadrature. For each species and
radius g = |G| we expand (V(g), V′(g)) into the original mode order.
At Γ, |k + G| = g, so each nonlocal projector can likewise share
(Rₗ(g), R′ₗ(g)/g), including the regularized zero limit. Each mode keeps
its own vector, atomic phase and angular factors. No interpolation or
tolerance-based merging enters the force or stress.

For N modes, S runs of equal radii and M radial samples per transform,
setup costs O(SM + N) per radial table instead of O(NM). The scan uses
constant extra space. Device layout and SCF work are unchanged.

Job `c-1cd9f070-43f` passed 70 scoped CTests, the Python adapter test
and the live QE 7.6 and CPU comparisons on both PW86PBE decks and their
PBE controls. Job `c-b2745532-19f` passed the libxc test. Maximum CUDA
errors against QE were 1.421e−6 Ha including −TS, 6.499e−6 Ha/Bohr per
force component and 1.187e−5 eV/Å³ over six stresses (rounded up).
Against CPU the bounds were 2.610e−8, 5.655e−7 and 9.933e−8 respectively.

One rank, four OpenMP threads, one OpenBLAS thread, one warmup and three
measured samples. Times are medians in seconds. Only CUDA before comes
from the baseline job `c-77f6040a-f55`.

| Deck | CUDA before | CUDA after | CPU | QE | CUDA vs CPU | CUDA vs QE |
|---|---:|---:|---:|---:|---|---|
| Si₂ | 2.4121 | 1.5371 | 4.6924 | 3.7316 | 3.05x faster than CPU | 2.43x faster than QE |
| H₃ | 0.8742 | 0.8318 | 0.8140 | 6.0699 | 1.02x slower than CPU | 7.30x faster than QE |
| Sum per repeat | 3.2863 | 2.3688 | 5.5056 | 9.8015 | 2.32x faster than CPU | 4.14x faster than QE |

The best warm CUDA sum fell from 3.2746 s to 2.3620 s. The combined
benchmark clears the CUDA targets. H₃ still misses the individual CUDA
target against CPU, and Si₂ CPU remains 1.26x slower than QE.
