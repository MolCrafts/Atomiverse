# Periodic London D2: skew Γ PBE water and SiC

`qe-7.6.jsonl` contains the live PWSCF 7.6 records, not an Atomiverse
baseline. Each line includes SHA-256 of the input, raw output and both
potentials, the printed correction in Ry, total energy in Ha, deck-ordered
forces in Ha/Bohr and compression-positive xx, yy, zz, xy, xz, yz stress in
eV/Å³. The decks translate the mixed NC H₂O fixture by 2.67 Å along x and
wrap the first H by −a. O precedes H in the potential list. The capture
stages the two versioned assets directly from `tests/data/pw/O_ONCV_PBE-1.2.upf`
and `regressions/pw/pbe-family/qe-inputs/h3-uks-pbesol/H_GTH_PBE_q1.gth`.

| Deck | s6 | cutoff (Bohr) | O, H C6 (Ry Bohr⁶) | QE Dispersion Correction (Ry) |
|---|---:|---:|---|---:|
| off | — | — | — | disabled |
| on | 0.82 | 17.3 | 48, 6 | −0.00215664 |
| scaled | 0.41 | 17.3 | 48, 6 | −0.00107832 |
| short | 0.82 | 9.4 | 48, 6 | −0.00163704 |
| long | 0.82 | 22.7 | 48, 6 | −0.00221217 |
| self | 0.82 | 17.3 | 48, 0 | −0.00063759 |
| below | 0.82 | 6.5 | 48, 0 | 0.00000000 |

Radii are 2.7 and 2.1 Bohr. `self` has only O self images: nonzero energy
and stress, zero force difference on every atom. `below` removes those
images as well. No electronic potential or occupation changes between decks.

## Displaced SiC

`sic-on.in` and `sic-off.in` use the same distorted zincblende primitive
cell, with C displaced from the quarter-sum of the lattice vectors along
all three axes. Both use four doubly occupied Γ bands, 16/64 Ry cutoffs,
a 16³ FFT mesh, no symmetry or inversion reduction, and PBE. Only the
London lines differ: s6 = 0.82, cutoff 17.3 Bohr, C6 = (120, 32) Ry Bohr⁶
and radii (3.1, 2.6) Bohr in Si,C order. These are fixture parameters,
not recommended material defaults.

Both scalar GTH-PBE-q4 potentials are from Krack, TCA 114, 145 (2005),
[CP2K v2025.1 data/GTH_POTENTIALS](https://github.com/cp2k/cp2k/blob/v2025.1/data/GTH_POTENTIALS).
The Si asset is shared with `pbe-family/qe-inputs/si2-rks-pbesol`.
For C, the published local radius and coefficients are 0.33847124,
−8.80367398 and 1.33921085. The only projector is s (radius 0.30257575,
h₁₁ = 9.62248665); the p entry has zero projectors, so neither scalar
representation stores that empty channel. The native lookup units check
both species' radii and all local and nonlocal coefficients.

## Four-band SiC qualification

The checked-in QE-only records come from Tack `c-784f5cd5-2cd`, run
`ee5a23090c184ef98b4fcf93712d7400`, in `pw-d2-sic-both-final1`. The same
job rechecked all seven water controls and repeated each on deck in a new
process. QE used one MPI rank; every participant used eight OpenMP threads
and one OpenBLAS thread. The native CPU and A100 CUDA runs used the same
executable. Times span process launch through exit for a fresh SCF, energy,
all forces and all six stresses, excluding asset staging and hashing. QE
converged in 20 iterations and both native backends in 19 on each SiC run.

| SiC | QE (s) | CPU (s) | CUDA (s) | Comparison |
|---|---:|---:|---:|---|
| on | 3.0701 | 1.3290 | 1.3091 | CPU 2.31x faster than QE; CUDA 2.35x faster than QE and 1.02x faster than CPU |
| off | 3.1974 | 1.3347 | 1.1844 | CPU 2.40x faster than QE; CUDA 2.70x faster than QE and 1.13x faster than CPU |
| on repeat | 3.0576 | 1.3281 | 1.1975 | CPU 2.30x faster than QE; CUDA 2.55x faster than QE and 1.11x faster than CPU |

QE printed −8.66837188 Ha on and −8.65884964 Ha off after Ry conversion.
Twice the difference is its printed −0.01904448 Ry dispersion correction.
The largest absolute change in force was 6.219e−5 Ha/Bohr and in shear
1.469e−4 eV/Å³. Checking differences at print precision is essential:
the force change by itself is smaller than the absolute force tolerance.

| Maximum absolute SiC error | Ha | Ha/Bohr | eV/Å³ |
|---|---:|---:|---:|
| CPU vs QE | 2.852e−6 | 5.007e−5 | 6.854e−5 |
| CUDA vs QE | 2.851e−6 | 5.016e−5 | 6.860e−5 |
| CUDA vs CPU | 1.022e−9 | 8.988e−8 | 9.288e−8 |
| On minus off vs QE, both backends | 7.273e−10 | 2.338e−9 | 6.504e−7 |

The total and difference gates below apply independently to each system.
The water tables describe the original water-only jobs; the four-band job
also stayed within their reported error bounds.

## CUDA image indexing and device publication

For image widths (a,b,c), decode index i as (i mod a, q mod b, ⌊q/b⌋),
where q = ⌊i/a⌋, before subtracting the half-widths and pair shift. Since
i < abc, the final coordinate needs no modulo. Use unsigned 32-bit division
when abc plus a block stride fits, otherwise 64-bit. This changes neither
the image set nor the O(N² M) traversal. `LondonSum.PublishAddsCpuSiCTermsToDeviceFrame`
checks device energy and extensive virial accumulation and all six decoded
force components against the CPU sum before any volume normalization.

Tack `c-0b85f6a6-d56` (`pw-d2-dispersion-cuda-port1`) repeated the same
one-rank, eight-thread protocol on A100. Maximum CUDA errors against live
QE 7.6 across SiC runs were 2.851e−6 Ha, 5.016e−5 Ha/Bohr and 6.860e−5 eV/Å³.
The CUDA lead over CPU did not persist on repeat.

| SiC | QE (s) | CPU (s) | CUDA (s) | Comparison |
|---|---:|---:|---:|---|
| on | 2.9997 | 1.3265 | 1.3109 | CPU 2.26x faster than QE; CUDA 2.29x faster than QE and 1.01x faster than CPU |
| on repeat | 2.9335 | 1.3184 | 1.3245 | CPU 2.23x faster than QE; CUDA 2.21x faster than QE but 6.1 ms behind CPU |

## Reproduction

From a fresh writable job copy with the benchmark Python dependencies,
`JOB` pointing at a fresh results directory and `atv_periodic_dft` built:

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export ATV_BENCH_PERIODIC=$PWD/build/autodev/bin/atv_periodic_dft
export ATV_BENCH_PERIODIC_CUDA=$ATV_BENCH_PERIODIC
python3 tools/qe_oracle/inputs/pw-d2-dispersion/capture.py --pw /usr/local/bin/pw.x --cases regressions/pw/d2-dispersion --output "$JOB/results.json"
cp "$JOB/results.json" "$JOB/qe-7.6.jsonl"
python3 regressions/pw/d2-dispersion/check.py "$JOB/results.json"
python3 regressions/pw/d2-dispersion/check.py "$JOB/results.json" cuda
build/autodev/bin/periodic_d2_bench --backend cpu --input "$JOB/qe/sic-on/qe.in"
build/autodev/bin/periodic_d2_bench --backend cuda --input "$JOB/qe/sic-on/qe.in"
```

Each `qe/<sample>/qe.out` is stdout from `/usr/local/bin/pw.x -in qe.in`.
Tack `c-96f9997a-cf7`, run `2d6e82741531439f815955870670fa99`, used one
MPI rank, eight OpenMP threads, one OpenBLAS thread. The first measured
`on` run and one warm repeat each launch a fresh process and SCF, with
no restart or cache flush. Wall time covers E, all forces and stress together:
QE 6.331 and 6.444 s, CPU 2.105 and 2.124 s (3.01x faster than QE on the
first sample and 3.03x faster than QE on the repeat).

| Maximum absolute error over decks | Ha | Ha/Bohr | eV/Å³ |
|---|---:|---:|---:|
| Total | 9.794e-7 | 6.183e-7 | 6.703e-7 |
| Total gate | 1e-5 | 1e-4 | 2e-3 |
| Difference from off | 3.770e-9 | 4.436e-9 | 8.661e-7 |
| Difference gate (printed precision) | 1e-8 | 1e-8 | 1.1e-6 |

## Same-job A100 comparison

Tack `c-d2a94b53-3b7`, run `46cdce53ff12498dbe73578fc07bd85e`, ran
the seven decks and an `on` repeat with one MPI rank, eight OpenMP threads
and one OpenBLAS thread. Both native participants used the same executable.
Times include process startup and the full E, nine forces and six stresses.

| Sample | QE 7.6 (s) | CPU (s) | CUDA (s) | Comparison |
|---|---:|---:|---:|---|
| on | 5.985 | 2.189 | 1.683 | CPU 2.73x faster than QE; CUDA 3.56x faster than QE and 1.30x faster than CPU |
| warm | 5.978 | 2.184 | 1.454 | CPU 2.74x faster than QE; CUDA 4.11x faster than QE and 1.50x faster than CPU |

| Maximum absolute CUDA error vs live QE | Ha | Ha/Bohr | eV/Å³ |
|---|---:|---:|---:|
| Total | 9.769e-7 | 5.728e-7 | 6.380e-7 |
| Difference from off | 3.770e-9 | 4.436e-9 | 8.661e-7 |

## Observable and implementation

QE tag `qe-7.6`: `PW/src/input.f90` (`iosys`), `Modules/mm_dispersion.f90`
(`init_london`, `energy_london`, `force_london`, `stres_london`),
`Modules/rgen.f90` (`rgen`), `PW/src/electrons.f90` (`electrons_scf`),
`PW/src/forces.f90` and `PW/src/stress.f90`. QE adds a geometry-only
correction to its SCF totals. Here it is added once after the electronic
derivatives, including when electronic stress uses a strain calculation.

For cell columns H, displacement d = rⱼ − rᵢ + Hn and r = |d| in Bohr,
tabulate A = s6 √(Cᵢ Cⱼ)/2 in Ha Bohr⁶ and b = 20/(Rᵢ + Rⱼ). With
t = exp(20 − br), f = 1/(1 + t), u = −Af/r⁶ and g = (−u/r²)(6 − brtf),
add u, opposite forces ±gd, and extensive virial −g d⊗d. The latter follows
from δd = δε d at fixed fractional coordinates; divide by volume once for
stress, without engineering shear factors. For br ≥ 60 the tail is negligible.

The involution (i,j,n) ↔ (j,i,−n) leaves energy and virial unchanged.
Visit every translation for i < j and only lexicographically positive n for
i = j. Self images move together, so have no force. Fold fractional offsets
s first; |sₖ + nₖ| ≤ cutoff ‖rowₖ(H⁻¹)‖ bounds each integer interval.
Reject distances outside the inclusive sphere and r² ≤ 1e−10 |a|² before
the square root. The fused pass needs O(S² + N² M) time and O(S² + N)
storage for S species, N atoms and at most M candidate translations per
pair. It neither sorts nor stores images and skips zero-strength pairs.

The CUDA sum instead assigns a directed row to each central atom. A block
reads the split device positions and cell, folds each pair and traverses
consecutive integer images in parallel. After folding, |sₖ| ≤ ½, so the
symmetric half-width floor(cutoff ‖rowₖ(H⁻¹)‖ + ½) encloses the same sphere.
Both directions contribute half of u and half of −g d⊗d. Only the central
atom receives gd, and only for distinct atoms. This doubles pair work but
avoids endpoint atomics, including for wrapped pairs. CUB reduces the ten
FP64 lanes per row and then the scalar totals across rows, preserving the
first atom's force. A single atom needs only the first launch. Work remains
O(S² + N² M) and scratch O(S² + N). The skew-cell unit comparison allows
1e−13 absolute error in atomic units for the different summation orders.
`forces_and_stress` shares one electronic state and adds D2 only after the
electronic derivatives, never inside a strained electronic evaluation.

For single-k restricted fixed occupations, CUDA starts the first Davidson
solve from the geometry table. At SCF iteration t > 0 the trial basis is
V = Ψ(t−1), the previous orthonormal Ritz columns. Copying these costs
O(N_G N_band) on device and needs no extra storage. Recompute H(t)V and
diagonalize V†H(t)V, expanding with the same preconditioned residuals and
stopping tests as before. Only the starting basis changes, not the operator,
occupations or density criterion. This avoids transforming all initial
geometry vectors again as the potential settles. The final derivative
solve still starts independently from the geometry table.
