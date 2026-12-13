# Displaced Si₂: nonzero NC-UPF Kleinman–Bylander forces

`input.in` is a restricted Γ PBE calculation in a 6 Å cube, with six bands,
eight valence electrons, Fermi–Dirac `degauss=0.02` Ry, 48/192 Ry cutoffs,
and a 60³ QE FFT grid. Both engines use `tests/data/pw/Si_lda_nc.upf` as-is
(scalar NC, no NLCC). The functional override is intentional. The atoms are
at (2, 2, 2) and (3.8, 3.2, 3.0) Å. Neither atom is at a symmetry zero.

## Independent pin

`qe.json` records the input, UPF and output SHA-256 digests, original numbered
output lines and converted values from Quantum ESPRESSO 7.6, Tack job
`c-177bc721-ab6`, run `92c934b37f9a410e998c6ae18e536dd5`, `qe-kb/qe.out`.
The deck and UPF hashes and every observable match the earlier 48-60 capture
from `c-dba5b993-acc` (output SHA-256
`c29e601ef9bba67203b1f0c65e8dddd4e6e9d60fe9c83ba709d931c14149650a`).

Lines 455 and 457 give −15.47365635 Ry **including** −TS = −0.06810230 Ry.
Lines 470–471 give total forces ±(0.022224745, 0.024003695, 0.020923205)
Ha/Bohr. Lines 472–474 independently give KB forces ±(0.022943860,
0.012770555, 0.009213575) Ha/Bohr. Subtracting the mean-free KB block
changes the largest total component by 0.02294386 Ha/Bohr, 229 times the gate.
Lines 496–499 give compression-positive stress. Conversion is 0.5 for Ry → Ha
and 0.5 × 27.211386245988 × 1.8897261245650618³ for Ry/Bohr³ → eV/Å³.

## Algorithm and reproduction

In QEF/q-e tag `qe-7.6`, `PW/src/forces.f90:forces` calls `force_us` (128),
assembles and corrects total forces (259–325), then prints the nonlocal block
(364–366). `PW/src/force_us.f90:force_us` forms ordinary overlaps (70–72),
differentiates β (74–88), contracts occupied bands (106–120), scales and
reduces (162–188). See `Modules/becmod.f90:calbec_bec_type`, `calbec_gamma`
and `calbec_k`. Atomiverse uses the full complex sphere, not QE's doubled
Γ half-sphere. Its momenta already include the inverse-length scale.
`setup_kb_projectors` rotates the complete same-l D blocks and β together.
`accumulate_nl_forces_k` uses those Hamiltonian panels, contracts all bands
at once and reuses the weighted overlaps for the three −i(G+k)β panels.
There is no augmentation term. The private breakdown takes the ionic + local
sum and the reduced KB accumulator before addition, without changing the
Hamiltonian, rerunning SCF or requesting another band solve.

In the staged job copy, with one MPI rank:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
case_dir=regressions/pw/nc-upf-kb-force
mkdir -p "$JOB/qe-kb/scratch"
cp "$case_dir/input.in" tests/data/pw/Si_lda_nc.upf "$JOB/qe-kb/"
(cd "$JOB/qe-kb" && /usr/local/bin/pw.x -in input.in > qe.out)
python3 tools/qe_oracle/pin_nc_upf_kb_force.py --input "$JOB/qe-kb/input.in" \
  --upf "$JOB/qe-kb/Si_lda_nc.upf" --output "$JOB/qe-kb/qe.out" --json "$JOB/qe.json"
```

For the standalone case only, append `add_executable(kb_cpu regressions/pw/nc-upf-kb-force/cpu.cpp)`
and `target_link_libraries(kb_cpu PRIVATE atomiverse)` to the staged root
CMake file before configuring the CPU PW closure. From that copy's root:

```sh
cmake --build build/autodev --target kb_cpu atv_tests -j 14
ctest --test-dir build/autodev -R 'PwForces.PwForcesFromBands' --no-tests=error --output-on-failure
OMP_NUM_THREADS=4 build/autodev/kb_cpu | grep '^{' > "$JOB/cpu.json"
python3 "$case_dir/check.py" "$JOB/cpu.json" "$JOB/qe.json"
```

`pw.nc-upf-kb-force.pbe` is the periodic benchmark row for public total
observables. The standalone case additionally requires closed-form stress,
checks KB separately and requires the same-state omission control to fail.

## CPU acceptance

In the same job, `cpu::pw::PW` converged in 16 iterations (eight electrons,
−TS = −0.06810242829116629 Ry). The free energy was −7.736828799709494 Ha,
or −6.247095e−7 Ha relative to QE (limit 1e−5 Ha). The combined evaluation
used one final-state sweep and analytic stress. Signed CPU minus QE residuals
follow; the last column omits only the KB force accumulator.

| Atom, axis | Total (Ha/Bohr) | KB (Ha/Bohr) | Without KB vs total (Ha/Bohr) |
| --- | ---: | ---: | ---: |
| 1 x | −8.472753e−6 | −1.268910e−5 | −0.022939644 |
| 1 y | −5.914865e−6 | −8.244735e−6 | −0.012768225 |
| 1 z | −3.786802e−6 | −6.303441e−6 | −0.009211058 |
| 2 x | +8.909987e−6 | +1.331638e−5 | +0.022939454 |
| 2 y | +6.142880e−6 | +8.566251e−6 | +0.012768132 |
| 2 z | +3.925234e−6 | +6.489095e−6 | +0.009211011 |

All six totals and all six KB values pass 1e−4 Ha/Bohr. All six omission
controls fail it. Stress residuals (xx, yy, zz, xy, xz, yz) in eV/Å³ are
(−6.634143e−8, −5.551008e−8, −2.893706e−7, +2.857410e−7, −4.094021e−8,
+8.732119e−8), each within 2e−3 eV/Å³.

## A100 acceptance

Tack job `c-58c51399-a3f`, run `0bf881ae7a8144f2915bde0b96fcf514`, ran
both methods and live QE 7.6 together. `qe-kb/qe.out` SHA-256 was
`3e204f604bb5d6563e5fb9d04f5dd484bfc177a361083ba0c4442f3da6f85c76`.
The input and UPF hashes and all QE observables match `qe.json`.
CUDA converged in 15 iterations to −7.73682892719155 Ha including
−TS = −0.06810244225630294 Ry. Maximum absolute differences:

| Comparison | Energy (Ha) | Total force (Ha/Bohr) | KB force (Ha/Bohr) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: | ---: |
| CUDA vs QE | 7.522e−7 | 8.664e−6 | 1.345e−5 | 2.972e−7 |
| CUDA vs CPU | 1.275e−7 | 2.466e−7 | 1.306e−7 | 2.723e−8 |

`project_frozen_nonlocal` shares β, C and DC with the analytic virial.
For the `force_us` contraction, `frozen_mul_q` and cuBLAS form β†(qαΨ);
`frozen_force_overlap` accumulates the occupation-weighted imaginary part
by atom. The diagnostic run retains KB and local + ionic panels separately
until the normal final download. Without KB, all six CUDA force residuals
against QE exceed 0.0092 Ha/Bohr. No second solve is involved.

For the staged CUDA build, retain `kb_cpu` and add `kb_cuda` from `cuda.cu`
in this directory, linking `atomiverse` with `CUDA_SEPARABLE_COMPILATION ON`.
Configure PW and CUDA with architecture 80, then run from the staged root:

```sh
cmake --build build/autodev --target atv_tests_cuda test_cuda_planewave_internal_frozen_operator_virial kb_cpu kb_cuda -j16
ctest --test-dir build/autodev -R 'FrozenOperatorVirial.AccumulateProjectedNonlocalForcesMatchesCpuBands' --no-tests=error --output-on-failure
for backend in cpu cuda; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 build/autodev/kb_$backend | grep '^{' > "$JOB/$backend.json"
  python3 "$case_dir/check.py" "$JOB/$backend.json" "$JOB/qe.json"
done
python3 "$case_dir/check.py" "$JOB/cuda.json" "$JOB/cpu.json"
```

## CPU continuation: matched grid and shared overlaps

The earlier native run used the automatically admitted 54³ base grid, not
the deck's 60³. The CPU case now requests 60³ explicitly. This changes no
Miller cutoff, band count, filling or SCF tolerance. The separate GGA
quadrature retains its normal threefold oversampling in each dimension.
The automatic grid remains the default for other callers.

For a combined force/stress evaluation, the CPU now uses the original
radial basis of the nonlocal virial instead of rotating the projectors a
second time or running the force-only GEMMs. For each atom and band, let
`q = G + k`, `t_i(G) = conj(B_Gi) Ψ_G`, `C_i = Σ_G t_i(G)` and
`S_iα = Σ_G q_α t_i(G)`. The phase derivative gives `∂C_i/∂R_α = i S_iα`.
Thus the force is `2 Σ_kn w_k f_kn Im[(D C)† S_α]`. The implementation
contracts every same-l pair, including off-diagonal radial couplings, with
the same C used for energy and strain derivatives. No half-sphere doubling,
extra reciprocal scale, entropy correction or augmentation is applied.
The affine strain derivative holds fractional positions fixed, so the
atomic phase cancels there. See QE `PW/src/stress.f90:stress` and its
kinetic/nonlocal, local, Hartree, gradient and Ewald terms. The reported
stress is `−Ω⁻¹ ∂F/∂ε` in xx, yy, zz, xy, xz, yz order.

For P projector components, G modes and N bands per atom, the moments add
O(3PGN) multiply-adds to the existing jet traversal and O(3P) temporary
complex values per band. Only the rank-local KB contribution is reduced,
in frame order. Exact-radius reuse reduces radial quadratures per channel
from G to the number of distinct floating-point norms; phases, harmonics
and gradients remain direction-specific. `check.py` checks the converted
sum to 1e−12 Ha/Bohr and requires **each** omission residual to exceed
1e−4 Ha/Bohr. The independent pin rejects a weak raw or mean-free KB
component and mismatched deck or UPF hashes.

Tack `c-468817ed-54b`, run `5d0a49bec4a14d05b223b03ecc798fab`, captured
QE 7.6 `qe-kb/qe.out` SHA-256
`d82b2e4ff24a909cb816d05fc3459dc59854ead21461695f38c2be17f804ea34`.
Input and UPF SHA-256 match `qe.json`. The energy and entropy (455, 457),
total and KB forces (470–474), and stress (496–499) reproduce the archived
numbers. Lines 14–15 confirm one rank and four OpenMP threads.

The instrumented **automatic-grid baseline** measured setup 2.391 s,
9 FFT plan sets 0.013 s, 89 forward/125 inverse real transforms 7.109 s,
1021 forward/1123 inverse complex transforms 3.601 s, 1021 Hamiltonian
applications 4.447 s, 17 Davidson calls 8.573 s and analytic virial 1.496 s.
Intervals overlap. On the same final bands, median times over 11 trials
for forming `B†[Ψ,qxΨ,qyΨ,qzΨ]` including packing were 7.839 ms by family,
6.588 ms with all columns and sequential axes, and 6.554 ms with one wide
GEMM. Those trials are not whole-run timings. The combined path instead
avoids the separate panel construction. PW uses the existing size-based
FFTW OpenMP policy and consumes disposable aligned XC spectra directly.

The matched-grid CPU run converged in 16 iterations to −7.736828798204373
Ha including −TS = −0.06810242833963759 Ry. Maximum absolute errors against
the live QE run were 6.233e−7 Ha, 8.598e−6 Ha/Bohr total force, 1.287e−5
Ha/Bohr KB force and 2.887e−7 eV/Å³ stress. The smallest omission error was
0.00921103 Ha/Bohr; the maximum assembly residual was 1.05e−17 Ha/Bohr.

Wall seconds from process launch through exit, including output, on the
same worker with `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, one rank
and no binding overrides. Each warm pair ran QE then CPU, in fresh
processes with fresh QE scratch and no saved SCF state. Cold denotes the
first invocation of each executable, not an OS cache flush.

| Executable | Cold | Warm 1 | Warm 2 | Warm 3 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| QE 7.6 `pw.x` | 6.3364 | 6.2937 | 6.0014 | 5.7445 | 6.0014 |
| `kb_cpu` | 15.3906 | 15.1849 | 15.1647 | 15.2773 | 15.1849 |

CPU was **2.53x slower than QE** by warm median. The speed target remains
open. CUDA was not run in this CPU continuation; the earlier A100 results
do not establish matched-grid performance or accuracy for a new CUDA port.

## Matched-grid CUDA force contraction

Both case drivers now request the same 60³ base grid. On the final device
bands, write `G` for the number of modes, `P` for the number of projector
columns, `N` for the number of bands and `q = G_vector + k`. Reuse the
stress projection `C = B† Ψ` and `U = D C` before stress overwrites `B`.
Instead of differentiating each projector as in `force_us` above, move
the real diagonal momentum through the inner product. A grid-stride pass
over contiguous mode rows packs `[qx Ψ | qy Ψ | qz Ψ]`. One complex FP64
GEMM applies `B†` to this panel to give the three moments `S`.

For atom `a` and direction `d`, the force increment in Ha/Bohr is
`2 w Σ_n f_n Σ_{p in a} Im(conj(U_pn) S_dpn)`. The derivative of `B†`
contributes `+i q`, and the negative energy gradient gives the positive
imaginary part. No extra spin or Γ multiplier is applied. Only the first
column in each contiguous atom segment starts a reduction. Three warps
reduce channel/band pairs, one warp per direction, and each writes once
into the existing accumulator. This costs `O(3 G P N)` for GEMM and
`O(3 P N)` for reduction, with `3 G N + 3 P N` complex scratch entries
allocated at setup. The virial reuses the first moment panel. The operator
unit compares both one and two accumulations with CPU final-band forces at
Γ and shifted k; the displaced case additionally checks the same-state
omission control and the independent QE pin.

### A100 measurements

Clean Tack job `c-404ae863-6c9`, run `f8bc17da59f64ac4bba30ba4a7a46f2d`,
built both drivers and passed all 28 selected CUDA units. Each of four
fresh-process triples ran QE 7.6, CPU and CUDA in order, one MPI rank,
four OpenMP threads and one OpenBLAS thread. `final-qe-3/run.out` is the
last live oracle, parsed with `tools/qe_oracle/pin_nc_upf_kb_force.py`.
All four triples passed `check.py` for CPU vs QE, CUDA vs QE and CUDA vs
CPU, including the omission and assembly controls. Last CUDA free energy:
−7.736828925651976 Ha (−TS = −0.06810244230474201 Ry), 15 iterations.

| Last CUDA comparison | Energy (Ha) | Max total force (Ha/Bohr) | Max KB force (Ha/Bohr) | Max stress (eV/Å³) |
| --- | ---: | ---: | ---: | ---: |
| Absolute error vs QE | 7.507e−7 | 8.355e−6 | 1.300e−5 | 2.972e−7 |
| Absolute error vs CPU | 1.275e−7 | 2.466e−7 | 1.306e−7 | 2.724e−8 |

| Wall seconds | Cold | Warm 1 | Warm 2 | Warm 3 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| QE | 6.0244 | 5.6991 | 6.0648 | 6.6845 | 6.0648 |
| CPU | 15.1909 | 15.6914 | 15.8793 | 15.2763 | 15.6914 |
| CUDA | 7.4378 | 7.3109 | 7.3003 | 7.3672 | 7.3109 |

CUDA was **2.15x faster than CPU** but **1.21x slower than QE**. CPU was
**2.59x slower than QE**. The end-to-end speed target remains open.

The separate CUDA-event probe in `c-ae1dcd3f-4d0` compiled each operator
directly, using zero-filled panels of 8217 modes, 36 columns and six bands.
Median of nine groups of 200 calls after 20 warmups: 84.41 µs for three
atomic passes and 35.20 µs for the wide reduction, **2.40x faster than the
atomic path**. The clean job measured 35.84 µs. Six contiguous 60³ inverse
Z2Z transforms took 132.59 µs serially or 58.45 µs with `cufftPlanMany`.
This excludes scatter and density accumulation; the solver owns a single
orbital grid, not six contiguous grids. No batched FFT is assumed in the
whole-process results.

## Explicit-grid XC quadrature

QE 7.6 `PW/src/v_of_rho.f90` (`v_xc`) evaluates XC on the dense grid.
The live deck reports 60 × 60 × 60. Previously, even an explicit grid
selected a separate 180³ PBE quadrature. In profile job `c-2e309355-693`,
the nine FFT plan sets cost 0.024 s and the force assembly 0.044 s, while
89 real forward transforms took 1.035 s. With explicit-grid quadrature the
same 89 transforms took 0.037 s. These are instrumented intervals, not
whole-process timings.

An explicit `fft_grid` now fixes the density and XC mesh together. For
N = nx ny nz, the discrete energy is Ω/N Σᵢ ρᵢ εxc(ρᵢ, ∇ρᵢ), with gradients
from iGρ(G). The potential uses the adjoint Fourier projection and stress
differentiates that same sum at fixed fractional nodes. Strain retains the
mesh and mode indices. No density or orbital modes are dropped. Pointwise
work and scratch scale as O(N), transforms as O(N log N); this removes
26 of every 27 GGA quadrature points on this deck. Nonlinear quadrature
error depends on the mesh: check convergence when specifying a grid.
Automatic grids retain the 3/2 LDA and 3 GGA padding factors.

Clean Tack job `c-995d82b9-bf4`, run `ad22ce46655a4d108b49e0ab0fece38c`,
compared both builds without instrumentation on one A100, one MPI rank,
four OpenMP threads and one OpenBLAS thread. Best of three after warmup:

| Wall seconds | QE 7.6 | CPU | CUDA |
| --- | ---: | ---: | ---: |
| Before | 5.5561 | 15.8828 | 7.2583 |
| Explicit XC grid | 5.5149 | 7.4977 | 7.2693 |

CPU was 2.12x faster than before. CUDA time was effectively unchanged.
CPU remained 1.36x slower than QE and CUDA 1.32x slower than QE.
CUDA was 1.03x faster than CPU. Across both revised paths the maximum
absolute errors against live QE were 3.63e−7 Ha in free energy, 5.75e−7
Ha/Bohr in total force, 3.40e−7 Ha/Bohr in KB force and 3.42e−7 eV/Å³
in stress (rounded up). Every omission control still failed as required.

## Adaptive Davidson residuals for restricted smearing

In Tack profile `c-47a4e6eb-85d`, 17 CPU Davidson solves took 6.248 s,
including 2.228 s for 1,021 Hamiltonian applications. Nine FFT plan sets
took 0.012 s and force assembly took 0.043 s. The subsequent incremental
test link used stale objects; the timing comparison below uses a separate
uninstrumented job that explicitly rebuilt all changed translation units.

QE 7.6 adjusts `ethr` during SCF (`PW/src/electrons.f90`, `electrons_scf`,
and `PW/src/c_bands.f90`, `c_bands`). The live output here goes from
1.03e−3 on step two to 5.01e−4 on step three. Rather than equate an
eigenvalue change with a residual norm, Atomiverse uses its unmixed density
residual rᵢ = ‖ρout − ρin‖₂ to schedule the band residual threshold in Ha:

    τ₀ = max(τfinal, 1e−3)
    τᵢ₊₁ = max(τfinal, min(τᵢ, 0.1 rᵢ))

This scalar update costs O(1) and reuses the existing density reduction.
It avoids expanding early subspaces for bands already below τᵢ, saving
O(N log N) FFT work per omitted Hamiltonian application on an N-point grid.
SCF can only finish after a solve using the original τfinal (CPU 0.1 times
the SCF tolerance; CUDA 1e−6 Ha) and the original density test. No bands,
occupation tails, entropy terms or force/stress contractions are removed.

Clean Tack job `c-ee114c29-1b1`, run `396599a06674491a9b12d74c0ec15612`,
one A100, one MPI rank, four OpenMP threads, one BLAS thread, best of three
whole-process times after one warmup per executable:

| Wall seconds | QE 7.6 | CPU | CUDA |
| --- | ---: | ---: | ---: |
| Fixed threshold | 5.6412 | 7.4977 | 7.3398 |
| Adaptive threshold | 5.6755 | 4.0017 | 7.2449 |

CPU was 1.87x faster than before and 1.42x faster than QE. CUDA was
1.01x faster than before but 1.28x slower than QE and 1.81x slower than
CPU. The CUDA target remains open. All archived, live and CPU/CUDA checks
passed for free energy, each total and KB force component and all six stress
components. Removing the KB term still failed the force check.

## CUDA frozen-operator setup: exact radial shells

Tack `c-347cde70-945`, run `fba9a19c53824566b11c6ae651631956`, profiled
the baseline separately from the timed runs. Preparing 65,267 local modes
took 5.537 s and 49,302 projector rows took 0.658 s. By contrast, 16
Davidson solves took 0.409 s with one solver FFT plan.

For the `PW/src/force_us.f90:force_us` and `PW/src/stress.f90:stress`
observables described above, CUDA setup now uses the CPU frozen operator's
exact-radius reuse. Per species, tabulate `(V(g), V′(g))` at `g = |G|`;
per radial projector, tabulate `(R(q), R′(q)/q)` at `q = |G+k|`. Only
equal floating-point radii share a result, including the analytic zero
limits. The tables expire after each channel. Every mode keeps its own
phase, direction and original position in the device arrays. For M modes,
S distinct radii and L radial mesh points, expected work per channel drops
from O(ML) to O(M + SL), with O(S) temporary host storage.

Best of three whole-process wall times after one warmup, one A100, one MPI
rank, four OpenMP threads and one BLAS thread, without instrumentation:

| Wall seconds | QE 7.6 | CPU | CUDA |
| --- | ---: | ---: | ---: |
| Before | 5.6323 | 3.9989 | 7.3416 |
| Exact radial shells | 5.6705 | 3.9722 | 1.1537 |

CUDA was 6.36x faster than before, 3.44x faster than CPU and 4.92x faster
than QE. CPU was 1.43x faster than QE. All archived, live and cross-backend
checks passed, including the KB omission control. In `final-cuda-3` the
absolute free-energy error against live QE was 3.71e−7 Ha or less; maximum
component errors were below 5.87e−7 Ha/Bohr for total forces, 3.09e−7
Ha/Bohr for KB forces and 3.39e−7 eV/Å³ for stress.
