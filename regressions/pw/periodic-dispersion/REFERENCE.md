# Periodic PBE D3 — fixed occupations, Γ

## Oracle and reproduction

The original 15 entries in `pins.jsonl` contain totals printed by QE 7.6 `pw.x`,
one MPI rank, four OpenMP and OpenBLAS threads. Each row records the SHA-256
of the executable, input, pseudopotentials and raw output. The original runs
used the `pw-periodic-dispersion-cpu-oracle` Tack job
(`c-6ae45c4b-cd9`, run `ddc70f485f674ea49a35cbd151b6ea42`). From the source
copy in the job image:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python3 tools/qe_oracle/inputs/pw-periodic-dispersion/capture.py \
  --pw /usr/local/bin/pw.x --cases regressions/pw/periodic-dispersion/qe-inputs \
  --output "$JOB/results.json"
```

The capture program stages `tests/data/pw/O_ONCV_PBE-1.2.upf` and
`regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth` as needed.
Divide the final `!` energy and ordered Ry/au forces by two. Multiply the
Ry/bohr³ stress by `13.605693122994 / 0.529177210903³` for eV/Å³, in
xx, yy, zz, xy, xz, yz order (compression positive).

`water` is the periodic benchmark's skew H–O–H deck. `dense` shortens the
cell and stretches one OH bond (QE prints H coordination 0.591). With just
two atoms every triangle in `hydrogen` necessarily repeats a basis index.
Each geometry has an uncorrected control and both damping choices with and
without ATM. The consumer `probe.cpp` links only `atomiverse` (C++20);
`python3 regressions/pw/periodic-dispersion/check.py build/autodev/pw_d3`
runs it from the source root. One `forces(frame, true)` publishes energy,
forces and extensive virial from the same SCF. Total limits are 1e-5 Ha,
1e-4 Ha/Bohr per component and 2e-3 eV/Å³ per stress component. Differences
against off and against the corresponding two-body run separately require
nonzero energy changes and errors below 1e-7, 1e-6 and 2e-5 in those units.

The clean Release build in `pw-periodic-dispersion-cpu-verify` (Tack
`c-efdc6164-485`, run `173828558fbf4aaf93458c951ce33457`) passed all five
`PeriodicD3` units. The first 15 public-consumer comparisons gave these
maximum absolute errors, rounded up:

| Observable | Ha | Ha/Bohr | eV/Å³ |
| --- | ---: | ---: | ---: |
| Total | 1.05e-6 | 8.55e-6 | 8.72e-6 |
| D3 minus off or ATM minus pair | 3.58e-9 | 4.79e-9 | 8.80e-7 |

`results.json` in that run contains per-case elapsed seconds and errors;
`repeat/results.json` holds the same-pod QE measurements. Both subprocess
timers include program startup and the entire energy/forces/stress solve.
QE uses the deck's 72³ FFT mesh and PW selects its native FFT mesh from the
same cutoff. No separate energy-only timing is included.

Same-pod repeat, one rank and four threads each, wall seconds (join the
second CPU pass with `repeat/results.json` by case, not the initial
`qe_seconds` pin field):

| Case | QE | CPU | CPU relative to QE |
| --- | ---: | ---: | --- |
| water-zero | 5.8452 | 2.1376 | 2.73x faster than QE |
| water-zero-atm | 6.6722 | 2.1137 | 3.16x faster than QE |
| dense-bj | 7.9383 | 1.1291 | 7.03x faster than QE |
| dense-bj-atm | 10.4230 | 1.1986 | 8.70x faster than QE |
| dense-zero-atm | 10.7347 | 1.1826 | 9.08x faster than QE |

### Independent energy derivatives

Repeat the capture with `--cases regressions/pw/periodic-dispersion/derivatives`
in a separate job directory. `derivatives/pins.jsonl` records job
`c-2d46422c-34d` (`pw-periodic-dispersion-cpu-derivatives`, raw run
`2173a18be30e4358b46c43635f15ade5`). For each perturbation subtract the
uncorrected energy from BJ+ATM before central differencing. `xp`/`xm` move
the first H by ±0.001 Å in x. `sp`/`sm` apply x → x ± 0.001 y to positions
and lattice columns, so the negative derivative divided by volume is σxy
without a factor of two. From the printed QE totals:

| Correction | Energy difference | QE analytic difference |
| --- | ---: | ---: |
| First H Fx (Ha/Bohr) | 0.0029872054 | 0.0029884750 |
| σxy (eV/Å³) | 0.0016055105 | 0.0016031033 |

## Algorithms and data

QE source tag `qe-7.6`: `PW/src/input.f90` (`dftd3_iosys`),
`PW/src/electrons.f90` (`dftd3_pbc_dispersion`), `PW/src/forces.f90` and
`PW/src/stress.f90` (`dftd3_pbc_gdisp`). The reference is the ordinary
`dft-d3/core.f90` `pbcncoord`, `getc6`, `get_dC6_dCNij`, `pbcedisp`,
`pbcthreebody` and `pbcgdisp` path, not the Hessian implementation.
The H/O rows of `dft-d3/pars.f90` (Grimme et al., JCP 132, 154104, 2010)
are ordered by H CN (0.9118, 0) and O CN (0, 0.9925, 1.9887); cross terms
are transposed when species order reverses. The scaled covalent radii,
`r2r4` and triangular H–H/H–O/O–O damping radii follow QE's D3 tables.
Other species and non-PBE functionals are not extrapolated.

Wrap fractional positions and enumerate translations bounded by the ceiling
of the cutoff divided by each face height. Order sites by basis index, then
lexicographic translation. Anchor the least site at translation zero. Its
forward neighbors include all images of larger indices and only positive
translations of its own index. Each pair and each unordered pair of forward
neighbors thus represents one translation orbit, even for identical indices;
no further symmetry weight is applied. The closing edge is the difference of
the two displacements. Squared cutoffs are 9000 bohr² for dispersion and
1600 bohr² for coordination and every ATM edge.

Each short edge adds `h = 1/(1+exp(-16(Rcov/r-1)))` to both endpoints.
Interpolate C6 once per basis pair using normalized `exp(-4 |CN-CNref|²)`
weights. The derivative is `Σ w' (Cref-C6) / Σ w`; use the nearest reference
when weights vanish. `C8/C6 = 3 q_i q_j`. PBE zero uses s6=1, s8=0.722,
sr6=1.217, sr8=1 and exponents 14,16. BJ uses s6=1, s8=0.7875 and
`D = 0.4289 sqrt(C8/C6) + 4.4407` bohr. Both pair energies are linear in C6.

For squared triangle edges x,y,z let P=xyz, B=(y+z−x)(x+z−y)(x+y−z),
U=1+3B/(8P), A=U/P^(3/2). This is the cosine law without inverse angles.
With `g = (sqrt(P)/(R0ij R0ik R0jk))^(1/3)`, `f = 1/(1+6(0.75g)^−16)`,
and C9 the geometric square root of the three C6 factors, E=C9 f A.
The same traversal evaluates

```
A_x = P^(-3/2) [3 (B_x − B/x)/(8P) − 3U/(2x)]
E_x = C9 f [A_x + (8/3) A (1−f)/x],    E_C6 = E/(2 C6).
```

Accumulate the C6 chain into λ = ∂E/∂CN. Each short edge then adds
`−16 (λ_i+λ_j) Rcov h(1−h)/r³` to `p = 2 E_x`. For displacement d from
i to j, forces receive +pd and −pd, and W receives −p d⊗d even for self
images. The reported stress is W/Ω. No density or SCF iteration changes.

For N atoms, T candidate translations and m_i short forward neighbors,
work is O(N²T + Σ m_i²), storage O(N² + T + Σ m_i). Triangles are streamed,
not stored. Large lists use 16 interleaved OpenMP tiles with independent
force, CN and virial sums merged in tile order.

### CUDA translation and reduction

Compile the same consumer with `PROBE_CUDA` defined for the CUDA executable.
Pass the capture script's JSON lines as the second argument to `check.py`
to compare each executable to live QE rather than the archived pins.

The device partitions the forward list by ordered basis pair `i ≤ j`.
For face heights `h` in bohr, each segment reserves
`S = ∏ (2 ceil(40/h) + 1)` entries. Wrapping confines each fractional
offset to (−1, 1), so no translation outside this bound can contribute
to CN or ATM. A CUB block scan compacts each segment, retaining displacement,
squared length and coordination slope. A self-image contributes twice to CN. The longer 9000 bohr² pair traversal streams the shifts directly.

For `i ≤ j ≤ k` a block streams 16 × 16 tiles of the `ij` and `ik` segments
through shared memory. For `j = k` only the strict upper triangle survives.
This is the same translation-orbit ordering as the CPU list; each surviving
closing edge uses the shared analytic derivative above. Register sums of
energy, six virial lanes, endpoint forces and CN adjoints are reduced with
CUB before block-level FP64 atomic additions. The chain pass consumes the
completed adjoints on the same stream. Segment counts stay on device.
Storage is O(N²S + T), with no triple array. The pair scan costs O(N²T);
ATM adds O(N³ + Σ m_i²) including the basis-triplet dispatch. This layout
targets small periodic cells, not sparse large supercells.

### A100 comparison

Tack `c-c2280d6a-7f0`, run `91a54f1282314a51b84d3e49e66de697` under
`pw-periodic-dispersion-cuda-port`, ran QE 7.6, CPU and CUDA in one pod
with one rank, four OpenMP threads and four OpenBLAS threads. `live.jsonl`
holds the 15 QE pins, and `results.json` includes the per-case timings and
errors. All totals and correction differences passed on both backends.
Maximum CUDA absolute errors rounded up were 1.05e-6 Ha, 8.67e-6 Ha/Bohr
and 8.90e-6 eV/Å³. The unit comparison also detected a deliberately omitted
ATM contribution before the correct test was restored.

Wall seconds including startup, one joint solve per process:

| Case | QE | CPU | CUDA | CUDA relative to CPU |
| --- | ---: | ---: | ---: | --- |
| water-bj-atm | 6.3377 | 2.1868 | 1.3643 | 1.60x faster than CPU |
| hydrogen-zero-atm | 5.0551 | 1.6014 | 0.9301 | 1.72x faster than CPU |
| dense-zero-atm | 10.1623 | 1.2780 | 1.0272 | 1.24x faster than CPU |

### Exact radial reuse in shared PW setup

For fixed species and volume the screened local transform in
`nc_vloc_to_gspace` is radial: `V(G) = F(sqrt(G·G))`. The G list is sorted
by squared norm. Reuse the preceding value only for exactly equal radii,
including opposite vectors in skew cells. This preserves the quadrature
and zero-mode convention without interpolation. For N vectors, S consecutive
shells and R radial samples, work falls from O(NR) to O(N + SR) with O(1)
extra storage. The D3 terms and SCF thresholds are unchanged.

Tack `c-8f350f60-17d` (`pw-periodic-dispersion-both-opt1b`) used one rank,
one OpenMP and one OpenBLAS thread on an A100 pod. The instrumented CPU
process stopped early; 71 of 422 collected stacks included the local
transform. Timings below are separate, uninstrumented wall seconds for
complete dimer solves, best of three after warm-up.

| Damping | QE 7.6 | CPU before | CPU after | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: | ---: |
| BJ | 7.5034 | 3.7166 | 3.4090 | 2.0447 | 1.8799 |
| BJ + ATM | 8.8007 | 3.8637 | 3.5389 | 2.0236 | 1.9399 |
| Zero | 7.6093 | 3.7388 | 3.4073 | 1.9978 | 1.8859 |
| Zero + ATM | 8.6302 | 3.8604 | 3.5482 | 2.0202 | 1.9261 |

Across the 15 archived inputs and five dimer decks, maximum absolute errors
against live QE over both backends were below 1.79e-6 Ha, 8.67e-6 Ha/Bohr
and 8.90e-6 eV/Å³. All correction differences passed separately.

### CPU Davidson projection and rotation

On the BJ + ATM dimer, generic complex GEMM was the leading resolved CPU
function (82 instruction samples). The Davidson basis and its Hamiltonian
image already store each G-vector column contiguously. BLAS can therefore
form `S = V†(HV)` without packing a conjugated basis. Its column-major
upper triangle appears in the row-major lower triangle; move it to the
upper triangle and reflect by conjugation before diagonalization. For the
retained eigenvectors `C`, ordinary transpose of their row-major storage
gives BLAS the physical coefficients. Write `VC` directly to the bands and
`(HV)C` to the residual buffer, then subtract `(VC) ε`. For G plane waves,
M basis vectors and B bands this retains O(G M² + G M B) work and avoids
separate G × B Ritz matrices. The Hamiltonian and stopping test are unchanged.

Tack `c-aa35e169-daf` (`pw-periodic-dispersion-both-opt2`), one rank and
one thread each for OpenMP and OpenBLAS, A100. Seconds per complete solve,
best of three after warm-up:

| Damping | QE 7.6 | CPU before | CPU after | CUDA |
| --- | ---: | ---: | ---: | ---: |
| BJ | 7.6522 | 3.4073 | 3.0739 | 1.8740 |
| BJ + ATM | 8.8522 | 3.5463 | 3.2189 | 1.8978 |
| Zero | 7.6727 | 3.4153 | 3.0804 | 1.9865 |
| Zero + ATM | 8.6644 | 3.5460 | 3.2254 | 1.8757 |

All seven dispersion and six Davidson tests passed. Across 15 archived
and five dimer decks, both backends passed the correction checks and the
maximum absolute errors against live QE were below 1.79e-6 Ha, 8.67e-6
Ha/Bohr per force component and 8.90e-6 eV/Å³ per stress component.


### CUDA coordination scan

The pair grid and the coordination grid share an origin. For each face
height h in bohr their odd extents are L = 2 ceil(√9000/h) + 1 and
S = 2 ceil(40/h) + 1. The wrapped difference in fractional coordinates
has magnitude below one along each axis. A translation beyond the short
bound therefore has perpendicular distance greater than 40 bohr, even in
a skew cell. This is the screening used for QE 7.6 `pbcncoord`.

For each basis pair, decode the short index into centered integer
coordinates (x,y,z), z fastest. Read the original translation at
`floor(Lx Ly Lz / 2) + (x Ly + y) Lz + z`. This preserves the order of
the retained shifts and the positive half used for self images. At most
Sx Sy Sz entries can survive, so compaction fits the reserved segment.

Each thread accumulates h(r) as it writes the edge. One block reduction
per pair adds the sum to both endpoint coordination numbers, twice to a
single endpoint for self images. Only the slope is needed after C6
interpolation. The coordination scan visits O(N² Sx Sy Sz) candidates
instead of O(N² Lx Ly Lz), removes a separate kernel and saves eight
bytes per reserved edge. The long-range pair sum still visits the full
grid. The CPU calculation, ATM traversal and electronic solver are unchanged.

### A100 coordination validation

Tack job `c-45bcbaf8-839`, run `b570ae11bda14cd3befafb5b456a654b` in
`pw-periodic-dispersion-both-implement-a1b`, used one MPI rank, one OpenMP
thread and one OpenBLAS thread. The three appended `skew` pins came from
`extra.jsonl` in this run. The H pair straddles the periodic x boundary.
The unequal cell heights give the short grid three distinct extents,
exercising the mapping into the longer pair grid. Reproduce with the
capture command above using both thread counts set to one. Run the
checker on each probe with the resulting capture file.

All eight scoped tests passed. Across the 15 original cases and three
new cases, the maximum absolute errors rounded up were

| Comparison | Ha | Ha/Bohr | eV/Å³ |
| --- | ---: | ---: | ---: |
| CPU vs QE | 1.05e-6 | 8.55e-6 | 8.72e-6 |
| CUDA vs QE | 1.05e-6 | 8.67e-6 | 8.90e-6 |
| CUDA vs CPU | 2.52e-9 | 1.56e-7 | 1.77e-7 |
| Corrections vs QE, both backends | 3.58e-9 | 4.79e-9 | 8.80e-7 |

The eight independent QE perturbations gave 0.0029872054 Ha/Bohr
and 0.0016055105 eV/Å³. Both probes gave 0.0029884758 Ha/Bohr and
0.0016031443 eV/Å³ for the corresponding analytic corrections.

The coincidence test failed when the detection guard was removed in the
disposable job copy. The restored D3 suite passed. An earlier incremental
job (`c-3dfc09f4-769`) reused objects from before the geometry layout
change and failed with a CUDA allocation error. All numbers here come
from the clean rebuild.

Full cold-process wall seconds, best of three after one warm-up, with
every sample and executable hash in `results.json`. The before column
uses the CUDA D3 implementation from `12566a8eb` with the same CPU setup.

| Water deck | QE | CPU | CUDA before | CUDA after | CUDA relative to CPU |
| --- | ---: | ---: | ---: | ---: | --- |
| Off | 6.8676 | 1.9021 | 1.2630 | 1.3114 | 1.45x faster than CPU |
| BJ | 6.8264 | 1.9093 | 1.2742 | 1.2807 | 1.49x faster than CPU |
| BJ + ATM | 7.2290 | 1.9402 | 1.2694 | 1.2846 | 1.51x faster than CPU |

With a warmed CUDA context, three batches of 200 D3 constructions,
evaluations, retrievals and destructions gave these best mean times in ms.

| Deck | Before | After |
| --- | ---: | ---: |
| Water BJ | 1.898 | 1.922 |
| Water BJ + ATM | 2.195 | 2.215 |
| Dense BJ | 2.320 | 2.057 |
| Dense BJ + ATM | 3.052 | 2.779 |

The shorter scan helped the dense cases. No full-process improvement
was measured on water. For water BJ + ATM the target is 0.9701 s,
about 315 ms below the observed CUDA time. The isolated D3 cost was
only 2.2 ms. The historical dimer deck files were unavailable, so these
water measurements cannot establish performance on that benchmark.

### Device-controlled closed-shell Γ solve

The electronic calculation follows QE 7.6 `PW/src/electrons.f90`
(`electrons`), `PW/src/h_psi.f90` (`h_psi`), and the Davidson projection
in `KS_Solvers/Davidson/cegterg.f90` (`cegterg`). The implementation
adapts the CUDA graph and Jacobi kernels from Atomiverse commit
`a18c0949e` to the fixed-occupation case. The CPU solver and D3
formulas are unchanged.

For G plane waves, R FFT points, P projectors and B bands, each orbital
is a contiguous complex FP64 column. The Hamiltonian of a panel X is

```
HX = T X + gather(FFT[(Veff / R) IFFT(scatter(X))]) + β D (β† X).
```

The two unnormalized cuFFT transforms run in batches on contiguous
band-major grids. Two complex GEMMs surround a diagonal scaling. With
preallocated plans and work areas the cost is O(B R log R + G P B).
Density formation sums the B squared magnitudes at each grid point with
weight 2/Ω. The band energy is twice the sum of the occupied eigenvalues.

Within one fixed Hamiltonian let V contain the Davidson basis and let
M be its allocated width. Keep the upper triangle of A = V†HV separate
from the Jacobi scratch. For an expansion Δ, compute [V Δ]† HΔ with one
GEMM and append just the accepted columns, using the same device indices
as the basis. This costs O(G M B) per expansion and O(M²) cache space.
After restarting with the low Ritz vectors X, the retained block is
X†AX = diag(ε). For widths up to 64 that fit in shared memory, disjoint
pairs of columns rotate concurrently, with a barrier between right and
left rotations. Other panels use sequential pivot pairs. The active
dimension varies on device, so a fixed-size host invocation of Zheevd
would also diagonalize unused directions. The device solver checks
finite roots and sweep completion.

For G ≤ 4096, a CUB block reduction computes the residual and damped
direction norms together. Two orthogonalization passes precede a second
block reduction that normalizes and selects the direction. Larger G
uses device-pointer cuBLAS norms. A nested conditional graph repeats
expansions and the outer graph advances the Pulay ring, solves the
bordered mixing system and tests the mixed density residual. This path
requires CUDA 12.4 or newer and the default stages and criterion.

At the accepted mixed density the potential has changed. Reapply H to
the last Ritz panel, refine it and check the actual Hψ − εψ norms before
using one orbital set for both derivatives. The device adds D3 in atomic
units before certification, reflecting its six virials into the symmetric
tensor. The SCF result, force components and stress return together in
one pinned packet. The independent D3 test still retrieves the correction
alone. No state is reused across processes.

The probe reports `t_s` around the public `forces(frame, true)` call,
including setup and final publication. The checker retains subprocess
wall time as `seconds` and prints the ordered energy, forces and six stress
values for direct CPU and CUDA comparison. QE time includes launching
`pw.x` and completing that same deck.

### A100 closed-shell validation

Tack job `c-13eb6710-0e6`, run `7dcdb8135de147ae98510d609022f78d`
in `pw-periodic-dispersion-cuda-port-a3`, used one MPI rank, one OpenMP
thread and one OpenBLAS thread. All 46 scoped units passed. Removing the
diagonal from the incremental update made the batched CPU comparison
fail in the disposable source copy. It passed after restoration.

All 18 live QE 7.6 decks passed, including all force and six stress
components. Maximum absolute errors rounded up were

| Comparison | Ha | Ha/Bohr | eV/Å³ |
| --- | ---: | ---: | ---: |
| CPU vs QE | 1.046e-6 | 8.549e-6 | 8.716e-6 |
| CUDA vs QE | 1.046e-6 | 8.549e-6 | 8.716e-6 |
| CUDA vs CPU | 2.514e-9 | 1.381e-8 | 5.989e-9 |
| Correction differences vs QE, both backends | 3.575e-9 | 4.790e-9 | 8.791e-7 |

Summed seconds, one sample per deck per backend, using the timing
boundaries above. The job's `results.json` contains the individual rows.

| Decks | QE | CPU | CUDA | CUDA relative to CPU |
| --- | ---: | ---: | ---: | --- |
| Water BJ + ATM | 7.1789 | 1.8537 | 0.9872 | 1.88x faster than CPU |
| 14 with D3 | 106.8821 | 20.3314 | 10.5083 | 1.93x faster than CPU |
| All 18 including controls | 135.1187 | 26.1236 | 13.8782 | 1.88x faster than CPU |

Across the 14 corrected decks CPU was 5.26x faster than QE and CUDA
was 10.17x faster than QE. Five of those decks met the target of
2.00x faster than CPU. The aggregate CUDA speed target remains open.

### A100 projected eigensolver

Device timestamps around the graph nodes in Tack job `c-5e697193-4b0`
measured 2.729 s in the projection copy and Jacobi diagonalization over
326 Davidson sweeps of the BJ + ATM dimer (4.065 s public call). The
eight occupied bands give a capacity of 64, above the old parallel
limit of 48. The same region took 0.066 s for the water monomer.

For an active order m, each round assigns one warp to each disjoint
pivot pair. The pair rotations commute, so their product U gives
A ← U†AU and X ← XU for the eigenvectors. A round-robin schedule visits
every pair in m − 1 rounds for even m or m rounds with a dummy column
for odd m. Each sweep still costs O(m³) arithmetic. At most 32 warps
participate, with two rows per lane at width 64.

The kernel reserves 16 M (M | 1) bytes for the complex FP64 matrix
with odd leading dimension and, when available, 16 M² more for X.
At M = 64 these occupy 132,096 bytes together. Only the lowest B
sorted eigenvector columns need to leave shared memory for the two
Ritz rotations. The solver selects storage before graph execution.
The Hamiltonian, Davidson restart, residual tests and force and stress
certification are unchanged.

Tack jobs `c-84024d97-3e0` (before) and `c-314ae6d3-bad` (after)
used one MPI rank, one OpenMP thread and one OpenBLAS thread. Times
are seconds for the best of three complete passes after warm-up for
each group. QE and CPU columns come from the after job.

| Decks | QE 7.6 | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 118.2176 | 21.1289 | 11.2537 | 11.7275 |
| Five dimers | 40.2976 | 15.0781 | 19.4829 | 7.6865 |
| Original 20 | 158.6970 | 36.2070 | 30.7597 | 19.4361 |
| All 23 including skew cells | 175.1082 | 41.1242 | 32.8764 | 21.7495 |

On the original 20, CUDA was 1.86x faster than CPU and 8.17x faster
than QE. The five dimers ran 2.53x faster than the CUDA baseline.
The original 15 took 0.474 s longer. The target of running 2.00x
faster than CPU remains open.

All 17 scoped tests passed. The eight-band Fourier test uses harmonic
eight with amplitude 60 to exercise expansion beyond the 32 initial
columns. In a separate diagnostic after timing, amplitude 6 left a
1.071e-9 Ha residual with a preconditioned direction norm below 1e-12.
The solver correctly declined to certify it under the existing cutoff.

All 23 input sets matched the archive. Against live QE the largest
absolute errors across both backends were below 1.790e-6 Ha,
8.549e-6 Ha/Bohr and 8.716e-6 eV/Å³. CUDA differed from CPU by less
than 2.514e-9 Ha, 3.290e-8 Ha/Bohr and 6.132e-9 eV/Å³. All D3
correction differences passed, including the three-body increments.

### A100 closed-shell Davidson seeds, round 2

The device graph recycles the occupied Ritz panel between fixed-occupation
Γ iterations. This changes initialization in the Davidson solve corresponding
to QE 7.6 `KS_Solvers/Davidson/cegterg.f90` (`cegterg`). For every occupied
column x of the last sweep require ‖Hx − εx‖₂ ≤ the band tolerance.
Rejecting a nearly dependent search direction or reaching the iteration
limit does not establish that bound. The device checks the original
residual before the direction cutoff.

With B occupied bands, set V = [x₁ … x_B] on eligible iterations. Copying
the orthonormal Ritz panel costs O(G B). Recompute H_new V and V†H_new V
using the new potential, with zero padding for the fixed graph dimensions.
The active Jacobi problem starts at B columns, with O(B³) arithmetic per
Jacobi sweep. The original seed is used first, after failed certification,
on the last allowed iteration and to confirm convergence. A warm panel
alone could solve an invariant excited subspace, so a density residual
below tolerance after recycling triggers an independent original-seed
iteration before acceptance. The final derivative certification is unchanged.

Tack jobs `c-2bdb8e08-657` and `c-64647012-296` ran on A100 with one rank,
one OpenMP thread and one OpenBLAS thread. Separate device timestamps on
dimer BJ+ATM showed 326 Davidson sweeps before and 176 after. Projected
diagonalization fell from 349.0 to 153.3 ms, direction construction from
66.1 to 35.7 ms. The table gives seconds for the best of three complete
passes after one warm-up, without profiling. CPU and live QE 7.6 times
are from the after job. Both Atomiverse probes time public forces with stress.

| Decks | QE | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 120.5786 | 21.1624 | 11.7069 | 10.4638 |
| Five dimers | 41.4114 | 15.1474 | 7.5931 | 6.3674 |
| Original 20 | 161.9987 | 36.3658 | 19.3912 | 16.8438 |
| All 23 including skew cells | 178.7362 | 41.2879 | 21.5775 | 18.8893 |

On the original 20 CUDA was 2.16x faster than CPU and 9.62x faster than
QE. CPU was 4.45x faster than QE. All 17 scoped tests passed in both
jobs. All 23 input hashes matched the archive. Across both backends,
maximum absolute errors against live QE were below 1.801e-6 Ha,
8.552e-6 Ha/Bohr and 8.716e-6 eV/Å³. CUDA differed from CPU by less than
1.280e-8 Ha, 5.487e-9 Ha/Bohr and 1.540e-9 eV/Å³. All pair and three-body
correction checks passed against live and archived pins.

### A100 radial integrals for forces and stress, round 3

Host timestamps in Tack job `c-d0345751-35f` measured setup of the CUDA
frozen functional workspace before SCF. It took 575 ms of the 1499 ms
dimer BJ+ATM call and 386 ms of the 961 ms water BJ+ATM call. These
intervals include all workspace preparation, including radial quadrature.

The local and nonlocal terms correspond to QE 7.6 `PW/src/stres_loc.f90`
(`stres_loc`) and `PW/src/stres_us.f90` (`stres_us`). At fixed species and
volume the local pair (V(g), V′(g)) depends only on g = |G|. For a fixed
projector the pair (R(q), R′(q)/q) depends only on q = |G+k|. In the Γ
workspace, reuse each pair for consecutive exactly equal radii, including
G and −G in a skew cell. Compute phases and angular factors separately
for every vector. This keeps the zero-mode limits and quadrature unchanged.
For N modes, S runs of equal radii and M radial samples, each table costs
O(N + SM) instead of O(NM), with O(1) extra storage.

Tack jobs `c-fd7434a0-7cb` (before) and `c-a94a2a29-296` (after) used
one A100, one MPI rank, one OpenMP thread and one OpenBLAS thread.
Seconds are the best of three complete passes after one warm-up. QE and
CPU times are from the after job. Atomiverse times cover the public
forces call with stress.

| Decks | QE 7.6 | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 119.9499 | 21.2261 | 10.5414 | 8.6351 |
| Five dimers | 41.0077 | 15.1458 | 6.3540 | 4.9825 |
| Original 20 | 161.4720 | 36.3848 | 16.9663 | 13.6176 |
| All 23 including skew cells | 178.3894 | 41.3034 | 19.0311 | 15.2423 |

On the original 20, CUDA was 1.25x faster than before, 2.67x faster
than CPU and 11.86x faster than QE. CPU was 4.44x faster than QE.
Three individual decks fell short of running 2.00x faster than CPU.
CUDA was 1.90x faster than CPU on dense-bj and dense-off and 1.87x
faster than CPU on dense-zero.

All 17 scoped tests passed in both jobs and eight additional CUDA
frozen functional tests passed after the change. All 23 archived input
hash sets matched. Across both backends the maximum absolute errors
against live QE were below 1.801e-6 Ha, 8.552e-6 Ha/Bohr and
8.716e-6 eV/Å³. The corresponding CUDA–CPU differences were below
1.280e-8 Ha, 5.487e-9 Ha/Bohr and 1.540e-9 eV/Å³. All pair and
three-body correction checks passed against live and archived pins.

### A100 local-potential quadrature, round 4

Tack profile `c-655531e4-293` measured 93.7 ms on dense BJ+ATM and
293.3 ms on dimer BJ+ATM between k-point setup and the resident SCF
launch. This interval includes the entire frozen force and stress
workspace. For comparison, device timestamps measured 47.9 ms and
153.3 ms respectively in projected diagonalization.

The local contribution to QE 7.6 `PW/src/stres_loc.f90` (`stres_loc`)
requires the radial derivative at fixed cell volume. For each species
let \(w_i\) include the radial Jacobian and the Simpson coefficients of
`upflib/simpsn.f90` (`simpson`), including its even-mesh correction.
Precompute \(a_i=w_i r_i[r_i V_i+Z\operatorname{erf}(r_i)]\) once.
With \(s=Z\exp(-g^2/4)\) and \(g=|G|>0\), the tables are

\[
 V(g)=\frac{4\pi}{\Omega}\left[\sum_i a_i j_0(gr_i)-s/g^2\right],
 \qquad
 V'(g)=\frac{4\pi}{\Omega}\left[-\sum_i a_i r_i j_1(gr_i)
                  +s(1/2+2/g^2)/g\right].
\]

The second expression follows from \(j_0'=-j_1\). One CUDA block per
run of exactly equal radii reduces both sums in double precision, sharing
one sine and cosine evaluation per sample. Below \(gr_i=0.01\), Taylor
series through degrees six and seven avoid cancellation. The CPU finite
part and zero derivative remain in use for \(g^2<10^{-16}\). For M
samples, S runs and N modes per species, the work is O(MS + N), with
O(M + S) extra storage. Only O(M) evaluations of erf are needed.

Tack jobs `c-f45d339a-198` (before) and `c-5a4de97e-bb0` (after) used
one A100, one MPI rank, one OpenMP thread and one OpenBLAS thread.
Times in seconds are the best of three complete passes after one warm-up.
CPU and live QE times come from the after job. Atomiverse times cover
the public forces call with stress, including setup.

| Decks | QE 7.6 | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 120.4131 | 21.1386 | 8.6922 | 6.5667 |
| Five dimers | 41.2626 | 15.0705 | 5.0331 | 3.5589 |
| Original 20 | 161.8688 | 36.2271 | 14.0641 | 10.1299 |
| All 23 including skew cells | 178.5909 | 41.1393 | 15.6738 | 11.2985 |

On the original 20, CUDA was 1.39x faster than before, 3.58x faster
than CPU and 15.98x faster than QE. CPU was 4.47x faster than QE.
The smallest per-deck advantage was on dense-zero, where CUDA was
2.20x faster than CPU.

Both jobs passed the 17 scoped tests. The after job also passed eight
frozen functional tests. All 23 archived input hash sets matched.
Maximum errors across both backends against live QE were below
1.801e-6 Ha, 8.552e-6 Ha/Bohr and 8.716e-6 eV/Å³ for energy, every
force component and all six stress components. CUDA–CPU differences
were below 1.280e-8 Ha, 5.487e-9 Ha/Bohr and 1.540e-9 eV/Å³.
All pair and three-body corrections passed against live and archived pins.

### A100 atomic density and local potential, round 6

Tack profile `c-d5429519-41e` measured 210.9 ms in host problem
assembly for dimer BJ+ATM and 141.0 ms for water BJ+ATM. Projected
diagonalization took 153.4 ms and 37.2 ms respectively. The assembly
interval includes the basis and initial fields. It does not isolate the
radial integrals.

The CUDA setup now computes the local potential and atomic seed in one
pass over each species' radial mesh. This combines the screened local
transform described in round 4 with the atomic superposition used in
QE 7.6 `PW/src/atomic_rho.f90` (`atomic_rho`). For species s, define
\(S_s(G)=\sum_{a\in s}\exp(-iG\cdot R_a)\). With Simpson weights
\(w_{si}\) including the radial Jacobian, the input PP_RHOATOM samples
\(p_{si}\) already include \(4\pi r_i^2\). Then

\[
 Q_s(g)=\sum_i w_{si}p_{si}j_0(gr_i),\quad
 \rho(G)=\frac{N_e\sum_s S_s(G)Q_s(|G|)}
 {\Omega\sum_s S_s(0)Q_s(0)},\quad
 V_{\rm loc}(G)=\sum_s S_s(G)V_s(|G|).
\]

A species without PP_RHOATOM contributes its valence only at zero.
The CPU quadrature supplies the finite local term and total seed charge
at zero. For a vanishing total seed charge the zero mode is set to
\(N_e/\Omega\) and other modes keep their unscaled superposition.

One CUDA block evaluates both sums per run of exactly equal radii.
The same \(j_0\) feeds the local and charge reductions. The structure
factor is applied to both fields in mode order on the density stream.
For M samples, S runs, N modes and A atoms of one species, the work is
O(MS + AN) with O(M + N) scratch. The CPU SCF still uses the original
host quadrature. Neither the Davidson solver nor the D3 terms change.

Tack job `c-68fe3c9a-59d` paired the unchanged CUDA probe from
`220fc8a46` with the new build on one A100. Both ran against the same
fresh QE 7.6 pins with one MPI rank, one OpenMP thread and one OpenBLAS
thread. CUDA order alternated each pass. Seconds below are the best of
three complete passes after warm-up. Atomiverse times cover the public
forces call including setup and stress.

| Decks | QE 7.6 | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 118.2512 | 21.1227 | 7.0253 | 5.6686 |
| Five dimers | 40.5081 | 15.0777 | 3.8142 | 2.7154 |
| Original 20 | 159.0716 | 36.2248 | 10.8395 | 8.4349 |
| All 23 including skew cells | 175.5584 | 41.1506 | 12.0725 | 9.4071 |

On the original 20, CUDA was 1.29x faster than before, 4.29x faster
than CPU and 18.86x faster than QE. CPU was 4.39x faster than QE.
All 23 decks met the individual targets. The smallest margin was on
dense-zero, where CUDA was 2.25x faster than CPU.

The 17 requested tests and 32 tests in the expanded selection passed
(one overlap). In `c-f1062e94-6df`, omitting the density Bessel factor
failed the analytic seed test and restoring it passed. All 23 archived
input sets matched. Across both backends the largest absolute errors
against live QE were below 1.801e-6 Ha, 8.552e-6 Ha/Bohr and
8.716e-6 eV/Å³. CUDA–CPU differences were below 1.280e-8 Ha,
5.487e-9 Ha/Bohr and 1.540e-9 eV/Å³. All pair and three-body
correction checks passed against live and archived pins.

### A100 Jacobi pivot scheduling, round 7

Tack job `c-2778caf6-925` measured 153.2 ms for the projection copy
and Jacobi diagonalization over 176 Davidson sweeps on dimer BJ+ATM.
Direction construction took 35.5 ms. These device timestamps were
collected in a separate instrumented build of `b034d8ef0`.

For ring length R, round r and active warp p, the two rotating indices
are \((r+p)\bmod R\) and \((r-p)\bmod R\). Since \(0\le r<R\) and
\(0\le p\le\lfloor R/2\rfloor\), at most one subtraction or addition
of R is needed. Warp zero retains the fixed second index R. This
removes two runtime integer remainders per pair per round, preserving
pivot order, dummy-column handling, rotations and the O(m³) sweep cost
for active order m.

The same job alternated uninstrumented CUDA probes and ran CPU and
live QE 7.6 with one MPI rank, one OpenMP thread and one OpenBLAS
thread. Times in seconds are the best of three complete passes after
warm-up, using the public forces call with stress for Atomiverse.

| Decks | QE 7.6 | CPU | CUDA before | CUDA after |
| --- | ---: | ---: | ---: | ---: |
| Original 15 | 118.0356 | 21.1433 | 5.6895 | 5.7809 |
| Five dimers | 40.3496 | 15.0564 | 2.6837 | 2.6027 |
| Original 20 | 158.4565 | 36.2014 | 8.4878 | 8.4328 |
| All 23 including skew cells | 174.8190 | 41.1305 | 9.4571 | 9.4029 |

On the original 20, CUDA was 1.01x faster than before, 4.29x faster
than CPU and 18.79x faster than QE. CPU was 4.38x faster than QE.
The paired CUDA times improved on all three passes, though the best
gain was small relative to run-to-run variation. The five dimers
improved on every pass. The original 15 alone took 0.0914 s longer
at best. All 23 decks individually met the CUDA targets.

Both test selections passed (17 and 32 tests, one overlap). All 23
input sets matched the archived hashes. Across both backends the
maximum absolute errors against live QE were below 1.801e-6 Ha,
8.552e-6 Ha/Bohr and 8.716e-6 eV/Å³ for energy, all force components
and six stresses. CUDA–CPU differences were below 1.280e-8 Ha,
5.487e-9 Ha/Bohr and 1.540e-9 eV/Å³. Pair and three-body correction
checks passed against both live and archived pins.
