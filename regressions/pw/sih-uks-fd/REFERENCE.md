# Magnetic SiH at Γ, free-spin Fermi–Dirac filling

`input.in` and the two GTH-PBE files are the exact inputs to the archived
Quantum ESPRESSO 7.6 `pw.x` run. The potentials are the H and Si records from
`../pbe-family/qe-inputs/{h3-uks-pbesol,si2-rks-pbesol}`. This is a low-cutoff
cross-code fixture, not a basis convergence study. The skew cell, displaced
H, five bands per spin, 6/24 Ry cutoffs, 72³ QE grids, PBE and 0.02 Ry width
are fixed. Each species starts at polarization 0.2 (one electron in total);
there is no constraint on the final moment.

`qe.out.gz` is the complete stdout. `reference.json` records the executable,
input and uncompressed output SHA256s and the printed quantities. After 21
iterations QE reports `! total energy = -8.42456946 Ry`, including −TS of
−0.01850144 Ry, and a moment of 0.98 Bohr magnetons. The **non-local** force
on Si is (0.25634034, 0.18428855, 0.09023745) Ry/Bohr. H has no projectors.
This nonzero contraction requires a nonzero occupied Si projector overlap;
it is not an inference from a nonzero *total* force. Compare the two
total-force rows and the two nonlocal rows separately, including H's zeros.

## Algorithm provenance

QEF/q-e tag `qe-7.6`, `PW/src/weights.f90` (`weights`, `weights_only`),
`gweights.f90` (`gweights`, `gweights_only`) and `efermig.f90` (`efermig`)
use a single unconstrained electron count across both spin spectra, unit
capacity and a 1e-10 electron stopping criterion. The initial bracket is
the full spectral range extended by ten widths on either side. FD uses
direct bisection (300 iterations maximum), not MP refinement. `Modules/wgauss.f90`
(`wgauss`, −99) retains the FD occupation through argument magnitude 200;
the separate 36 bound in `Modules/w1gauss.f90` (`w1gauss`) applies only to
entropy. The native sweep converts 0.02 Ry to 0.01 Ha once. Its μ and entropy
are auxiliary diagnostics, not a correction to the accepted SCF free energy.

`PW/src/sum_band.f90` (`sum_band`, `sum_band_gamma`, `get_rho_gamma`) uses
the weighted orbitals in each channel. `PW/src/stres_knl.f90` (`stres_knl`)
and `stres_us.f90` (`stres_us`, `stres_us_gamma`) contract those occupations
with kinetic and projector derivatives. In the norm-conserving case Q=0.
`Modules/becmod.f90` (`calbec_gamma`, `calbec_gamma_acc`) corrects for Γ
half-space storage, not spin; no such doubling applies to full-complex
coefficients. `PW/src/stress.f90` (`stress`) sums these with local, Hartree,
XC and Ewald tensors. No occupation-response strain solve is required at
stationary fixed N and temperature.

## Reproduction

From the staged repository in a compute job with a fresh `$JOB` directory:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tools=tools/qe_oracle/inputs/pw-spin-smear-stress
python3 "$tools/capture.py" /usr/local/bin/pw.x --matrix --out "$JOB/qe-h3-matrix"
python3 "$tools/capture_deck.py" /usr/local/bin/pw.x regressions/pw/sih-uks-fd \
  --require-projector --out "$JOB/qe-sih-uks-fd"
for deck in regressions/pw/pbe-family/qe-inputs/h3-*; do
  python3 "$tools/capture_deck.py" /usr/local/bin/pw.x "$deck" --out "$JOB/qe-${deck##*/}"
done
```

Build `compare.cpp` as a standalone C++20 executable linked to `atomiverse`
in the staged copy, not a CTest. Build a second executable from the same
source as CUDA C++20 with `COMPARE_CUDA` defined. In both cases preserve
the accepted SCF energy including entropy, not the auxiliary band sum.

```bash
build/autodev/compare_cpu > "$JOB/native-cpu.log"
build/autodev/compare_cuda > "$JOB/native-cuda.log"
gate=regressions/pw/sih-uks-fd/gate.py
python3 "$gate" "$JOB/native-cpu.log" "$JOB"
python3 "$gate" "$JOB/native-cuda.log" "$JOB" "$JOB/native-cpu.log"
```

The optional third argument adds signed CUDA-minus-CPU errors to the
native-minus-QE checks. Both logs must cover SiH and the five H₃ functionals.
The SiH CUDA case also checks a moved method, a displaced geometry, a
rejected width and repeated parent `Evaluate` publication.
Limits: 1e-5 Ha for free energy, 1e-4 Ha/Bohr per force component, and
2e-3 eV/Å³ per compression-positive xx, yy, zz, xy, xz, yz component.
Divide QE energies and forces by two; multiply its Ry/Bohr³ tensor by
13.605693122994 × 1.8897261245650618³ with no engineering shear factor.

`reference.json` keeps QE's separate nonlocal force rows. `PWResult` on
`dev` exposes no projector-only force, so the comparator checks the total
force rows, which include the Si projector term of about 0.13 Ha/Bohr.

## CPU replay on dev, 2026-12-21

`compare.cpp` built against the CPU `cpu-unit-pw` library of `dev` at
`3627d3214` (x86_64, no GPU) was compared with the archived QE 7.6 numbers in
`reference.json` and `tools/qe_oracle/inputs/pw-spin-smear-stress/reference.json`.
QE was not rerun. Maximum absolute errors:

| Case | Free energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: |
| sih-uks-fd | 5.11e-8 | 4.29e-6 | 3.23e-5 |
| lsda-fd-0.02 | 8.81e-9 | 4.24e-8 | 4.60e-7 |
| pbe-fd-0.02 | 1.27e-7 | 9.16e-7 | 1.19e-5 |

The three H₃ PBEsol/revPBE/RPBE decks have no archived `reference.json`.
They need a fresh `capture_deck.py` run. CUDA was not run.

## Historical evidence (unmerged branch)

Everything below was measured on `autodev/pw-analytic-stress-cuda-gamma-uks-fd`
(`e110193ad`, based on `2c30ddfe5`), not on `dev`. That branch added
request counters to `PWResult` (analytic tensor, numerical stress calls,
final spin solves, joint fills, projector forces), which the comparator then
checked. Those counters were not merged. Its CUDA final fill was superseded by
the device-resident Davidson and final Fermi fill of PR #35 (`d27c54e26`).
The numbers below therefore do not qualify the CUDA path on `dev`; rerun the
comparator on the GPU node before claiming that.

### Live comparison, 2026-12-13

Tack `c-1999eacb-930` captured the six references before its separate
offline bridge build failed. The SiH binary and input hashes match the
archive; the fresh stdout SHA256, including timing, is
`7acdb8d3cfd1df0408dbfb6ded32c3b70d9725f2035b1a262de0f6f01b24340c`.
Tack `c-e4e02bcd-df3` used those same captures for both native executables
on the A100 image. Maximum absolute component errors across the six cases:

| Comparison | Free energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) | SiH nonlocal force (Ha/Bohr) |
| --- | ---: | ---: | ---: | ---: |
| CPU vs QE | 1.766e-7 | 4.289e-6 | 3.227e-5 | 6.812e-6 |
| CUDA vs QE | 1.785e-7 | 4.293e-6 | 3.228e-5 | 6.858e-6 |
| CUDA vs CPU | 1.749e-8 | 5.855e-8 | 3.253e-8 | 4.688e-8 |

The nonlocal comparison is for the builtin Si GTH-PBE projector. It does
not qualify a separate UPF reader or ultrasoft augmentation.

In the same job, the standalone comparison and three device unit executables
reported zero memcheck errors and zero leaked bytes. The overall job exited
nonzero because a fourth, host-only admission executable made no CUDA calls.
The separate instrumented rebuild wrapped direct CUDA runtime calls. Across
17 sweeps, from the packed band view through force/tensor contraction and
before certification, it recorded 135 D2D copies and no allocation, host
transfer or synchronization. This is **not** a device-only Davidson claim:
the preceding sweep recorded 1,826 D2H transfers, 17 H2D transfers and 1,570
stream waits. `DeviceBandSolver::solve` reads back eigensolver status,
eigenvalues and residual acceptance; `copy_final_bands` retrieves norms.

Final Tack job `c-23ab0c5c-441` (`pw-uksfd-cuda-gate18`, succeeded) repeated
the scoped build, all 58 focused tests, the six-case gates and memchecks.
Only the host-only rejection executable used `--require-cuda-init no`;
all four device executables ran with full leak checks and `--error-exitcode 1`.
The job retained `results.json`, `summary.json`, both native logs, raw QE
captures and sanitizer reports. Its generated build tree was removed on exit.

### Device final filling and orbital reconstruction

Tack `c-cd7881c8-6e1` (A100, `pw-uksfd-cuda-device20`) rebuilt both
comparators and captured all six live QE 7.6 cases in the same job. All
six CPU and six CUDA records passed, including CUDA versus CPU and the
separate SiH nonlocal force. The three `FrozenFunctionalVirial.FillFinalFd`
units passed, including a 602-level spin-major comparison with CPU filling.

The final sweep now copies each cuSOLVER spectrum into its own device slice
before the next solve. One CUB block performs the `efermig` bisection and
the `wgauss`/`w1gauss` sums described above. A batched inverse Z2Z transform
per spin implements the full-complex `sum_band` density using those device
occupations. Only the final fill status, population, entropy and chemical
potential are retrieved from that reduction, through pinned storage.

Full-run device residency still fails: `DeviceBandSolver::solve` reads back
eigensolver results and residual decisions, `copy_final_bands` reads norms,
and `PW::evaluate_` still fills the SCF spectra on the host. The earlier
instrumentation counts do not describe this revision.
