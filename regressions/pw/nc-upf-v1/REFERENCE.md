# Positional UPF v1: a non-diagonal Si₂ operator

`qe.json` contains eight independent Quantum ESPRESSO 7.6 `pw.x` pins.
The producing Tack job was `c-b5fab0b6-935` (`pw-nc-upf-v1-cuda-implement1`);
`qe/0/<case>/pw.out` in its job directory is the raw output. Each entry
records SHA-256 for the input, UPF and output and one-based output line
numbers. The stress line locates the heading immediately before its three
rows. `pin_nc_upf_v1.py` also checks the UPF against the MD5 printed by QE.

## Operator and provenance

The parent `tests/data/pw/Si_lda_nc.upf` is D. R. Hamann's ONCVPSP 3.3.0
scalar Si PZ potential, not a PBE-generated potential. The original XML
information block contains its generation input. Both engines explicitly
use PBE for the calculation. `fixtures.py` reads only the parent; run it in
an empty directory to regenerate the four archived files. It does not run
either solver or compute any reference observable.

The six projectors are three same-angular-momentum pairs with 196 samples
each, and the parent D is diagonal. For the s pair only, write

```
R = [ 3 -4 ] / 5       B' = B R       D' = Rᵀ D R
    [ 4  3 ]
D'12 = D'21 = 12 (D22 - D11) / 25
```

This takes linear work in the two radial columns and constant work for the
2 × 2 block. Since R is orthogonal, B′D′B′† = BDB†. XML stores the full
matrix and zero tails; v1 stores only nonzero upper-triangle entries and
the exact prefixes. The diagonal control deletes *only* D′12 and D′21.
For C = B′†Ψ the deleted term is 2 D′12 Re(C₁* C₂) per band before
k-point and occupation weighting. It contributes to both derivatives;
the control is a separate self-consistent calculation, not a subtraction
from a frozen band energy.

The record layout follows QEF/q-e `qe-7.6` (`9f93dde`),
`upflib/read_upf_v1.f90`: `read_pseudo_header`, `read_pseudo_mesh`,
`read_pseudo_local`, `read_pseudo_nl`, `read_pseudo_pswfc`, and
`read_pseudo_rhoatom`. See also `upflib/init_us_1.f90:init_us_1` and
`PW/src/{add_vuspsi,force_us,stres_us}.f90` (Γ and general-k applications,
forces and stress). The reader streams radial records in file order and
expands sparse D symmetrically once. For M mesh samples, W orbitals, P
projectors with supports Kᵢ, this takes O((4+W)M + ΣKᵢ + P²) work and
storage. Only Vlocal and D are halved from Ry to Ha. The shared NC owner
retains Bohr r and rab, r p, r R, and 4πr²ρ unchanged.

For the local term (QE 7.6 `upflib/vloc_mod.f90`, `init_tab_vloc`,
`interp_vloc`, `vloc_of_g` and `dvloc_of_g`), CPU and CUDA setup use
direct radial quadrature instead of interpolating a uniform momentum
table. Within one species, volume Ω and grid, tabulate
`A(r) = r [r Vloc(r) + Z erf(r)]` once. For each distinct nonzero `g = |G|`,
evaluate in Hartree units:

```
V(g)  = (4π/Ω) [∫ A(r) j₀(gr) dr − Z exp(−g²/4)/g²]
V′(g) = (4π/Ω) [∫ A(r) r j₀′(gr) dr + Z exp(−g²/4) (1/(2g) + 2/g³)]
```

The same Bessel evaluation supplies `j₀` and `j₀′(x)/x = −j₁(x)/x`.
The zero mode retains the finite `r [r Vloc(r) + Z]` integral and zero
slope. Only exactly equal floating-point norms share results; phases and
stress directions still use each original vector. With N vectors, S shells
and M radial samples, expected work is O(N + SM) instead of O(NM), with
O(N + M) auxiliary storage. Force-only grids omit slope quadrature.

The restricted smeared loop retains its existing band arrays by k-point
through the final force/stress sweep. A trial is used only on its own
G sphere, alongside the independent atomic/kinetic seed pool. All H images
are recomputed. For a nonzero preconditioned Davidson correction δ, the
independence test is on the twice-projected δ/‖δ‖, not its original size:
a high kinetic denominator can make ‖δ‖ tiny despite a failing residual.
The final solve targets half the acceptance residual to leave room for
roundoff in the independent Hψ check; its 40-sweep budget is unchanged.

## Matched runs

`gamma.in` and `k222.in` differ only in the k mesh (Γ or all eight unshifted
points). No symmetry or inversion reduction. The skew cell and displaced
positions are in Å. Six bands, 48/192 Ry cutoffs, 42³ FFT grids, FD width
0.02 Ry, mixing 0.2, 200 steps maximum. PW chooses 42³ from the padded
density sphere; QE specifies both grids explicitly. Both thresholds are
1e-11 (density-change norm in PW, estimated energy error in Ry in QE).

Inside a disconnected Tack job, configure the PW-only build with
`-DCMAKE_PROJECT_INCLUDE=/src-copy/regressions/pw/nc-upf-v1/probe.cmake`.
The probe is not registered with CTest. From `/src-copy`:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cmake --build build/autodev --target atv_tests upf_v1 -j 14
ctest --test-dir build/autodev -R 'UpfReader|DavidsonSolver|PwFinalState|^PW\.' --no-tests=error --output-on-failure
python3 tools/qe_oracle/test_pin_nc_upf_v1.py
python3 regressions/pw/nc-upf-v1/check.py "$JOB/qe" --repeats 1
python3 regressions/pw/nc-upf-v1/check.py build/autodev/upf_v1 "$JOB/matched"
```

The first invocation produces oracle-only `qe/0/pins.json`. To repin one
case, in its work directory run `/usr/local/bin/pw.x -in input.in > pw.out`
with fresh `scratch/` and `Si.upf`, then:

```sh
python3 /src-copy/tools/qe_oracle/pin_nc_upf_v1.py --input input.in \
    --upf Si.upf --output pw.out --json qe.json
```

The second invocation runs one cold and one warm repeat, fresh processes
and scratch each time, one rank each. Wall times include startup and all
three observables, excluding file staging and parsing. A backend executable
accepts `Si.upf` and mesh size `1` or `2`, returning one JSON record with
`energy`, six atom-major `forces`, and six `stress` values. `--cuda EXE`
adds comparison to both live QE and the same-run CPU result.

## Oracle sensitivity

The last `! total energy` already includes −TS. Divide that and the total
Cartesian force table by two. Multiply the first three columns of the
compression-positive stress table by 13.605693 / 0.5291772083³; use
xx, yy, zz, xy, xz, yz. The two encodings agree at QE print precision for
each coupled and diagonal run. Coupled minus diagonal:

| Mesh | ΔF_total (Ha) | Δforce on atom 1 (Ha/Bohr; atom 2 opposite) | Δstress (eV/Å³) |
| --- | ---: | --- | --- |
| Γ | −0.53735843 | +0.002837615, −0.025582060, −0.018987755 | +0.07618689, +0.00259839, −0.00585601, −0.00233212, −0.00058303, +0.01774615 |
| 2³ | −0.53390313 | −0.000585085, −0.016800690, −0.020683580 | +0.04763127, +0.01384765, +0.00643169, −0.00586244, +0.00155628, +0.00741963 |

`check.py` requires a resolvable change in every observable family and
gates each individual value and control difference at 1e-5 Ha, 1e-4
Ha/Bohr, and 2e-3 eV/Å³, without averaging.

## CPU evidence

Tack `pw-nc-upf-v1-cpu-residual`, `c-0e4791bc-c57`, succeeded. All 34
scoped C++ tests and both pin-parser tests passed. Across 16 live pairs,
the largest absolute differences were 1.415e-6 Ha, 3.177e-6 Ha/Bohr and
9.928e-7 eV/Å³ (rounded up). The largest errors in the *differences*
between coupled and diagonal runs were 3.147e-8 Ha, 4.728e-6 Ha/Bohr and
6.860e-7 eV/Å³. The job's `results.json` records the individual errors,
input/output hashes and elapsed seconds for each fresh process.

| Mesh and input | Cold QE (s) | Cold CPU (s) | Warm QE (s) | Warm CPU (s) |
| --- | ---: | ---: | ---: | ---: |
| Γ v1 coupled | 4.233 | 31.896 | 4.323 | 31.899 |
| Γ v1 diagonal | 4.419 | 31.169 | 4.494 | 31.301 |
| Γ XML coupled | 4.234 | 31.920 | 4.186 | 32.059 |
| Γ XML diagonal | 4.642 | 31.149 | 4.248 | 31.199 |
| 2³ v1 coupled | 14.964 | 86.025 | 15.124 | 84.800 |
| 2³ v1 diagonal | 12.388 | 93.841 | 12.812 | 93.060 |
| 2³ XML coupled | 14.686 | 85.232 | 17.349 | 85.216 |
| 2³ XML diagonal | 12.447 | 93.315 | 13.686 | 93.077 |

The speed target is **not met**. Warm coupled v1 was 7.38x slower than
QE at Γ and 5.61x slower than QE on the full mesh. In separate diagnostic
runs of these two cases, `c-f34e26a0-a74` measured 2.76/6.32 s setup,
23.54/69.35 s SCF (31/26 iterations), and 5.76/8.86 s remaining for
final bands, derivatives and process overhead. FFTW execution accounted
for 6.12/20.49 s within those totals. Direct projector-loop instrumentation
in `c-4e52d6b6-b11` measured 0.73/4.92 s over 2,165/14,632 Hamiltonian
applications. These instrumented times are not acceptance samples.

## CUDA operator and multi-k audit

The positional and XML files enter the same host reader. For a real symmetric
same-l block D = UΛUᵀ, `PWSetup` rotates the radial columns to B̃ = BU.
`DeviceBandSolver::apply_h` applies B̃ΛB̃†Ψ = BDB†Ψ with two complex FP64
GEMMs per new Davidson block and an intervening row scaling. Plane waves
are contiguous within each column. For G plane waves, P expanded projector
columns and b new trials, the contractions take O(GPb), with O(Pb) overlap
scratch. The local term reuses the stream's cuFFT plan.

For restricted FD meshes with more than one point, `PW::evaluate_` retains
the occupations from the common chemical potential. `FrozenFunctionalWorkspace`
uses those occupations and each point's last cached Ritz vectors, **not** a
Γ solve or `pw_stress_from_state`. It packs q = G+k and radial values and
slopes by sphere, sharing the original unrotated D, positions and channel
descriptors. The device constructs B and its derivatives. With C = B†Ψ and
T = DC, each nonlocal derivative is

```
∂E_NL = 2 Σ_kb w_k f_kb Re[(∂B† Ψ)_kb† T_kb].
```

The force and compression-positive virial use the negative position and
strain derivatives respectively. Stationarity of the FD free energy at fixed
electron count cancels the occupation variation against the entropy term.
The same T serves forces and strain. For radial block sizes p_j the extra
coupling work is O(b Σ_j p_j²) per point. Scratch fits the largest sphere;
the stream serializes its reuse. Kinetic and nonlocal terms accumulate with
the k weights. The last SCF real-space density accumulator already contains
Σ_kb w_k f_kb |ψ_kb|², so its FFT, local, Hartree, XC and ionic terms run
once per cell. The original Γ route retains its fresh final-band residual
check. The existing Davidson and SCF control loops still read host scalars;
this is not evidence of a synchronization-free solver.

Configure as above with CUDA enabled and architecture 80, then run:

```sh
cmake --build build/autodev --target atv_tests atv_tests_cuda upf_v1 upf_v1_cuda \
  test_cuda_planewave_internal_device_solver test_cuda_planewave_internal_frozen_operator_virial \
  test_cuda_planewave_internal_frozen_functional_virial -j16
ctest --test-dir build/autodev -R 'UpfReader|FrozenOperatorVirial|FrozenFunctionalVirial|DeviceBandSolver' --no-tests=error --output-on-failure
python3 regressions/pw/nc-upf-v1/check.py build/autodev/upf_v1 "$JOB/matched" --cuda build/autodev/upf_v1_cuda --repeats 1
```

## CUDA evidence

Tack `pw-nc-upf-v1-cuda-port2`, `c-6e5fe41e-ddf`, succeeded on an A100
(sm_80). The focused positional test and all 54 scoped tests (27 CUDA)
passed. The eight live QE 7.6 comparisons, CPU/CUDA comparisons and all
coupling controls passed. Maximum absolute CUDA errors against QE, rounded
up, were 1.415e-6 Ha, 3.092e-6 Ha/Bohr and 1.003e-6 eV/Å³. For coupled
minus diagonal they were 3.146e-8 Ha, 4.740e-6 Ha/Bohr and 6.846e-7 eV/Å³.
The job's `results.json` holds all components and hashes. Each time below
is one fresh process in the same job, one rank, four OpenMP and BLAS threads.

| Mesh and input | QE (s) | CPU (s) | CUDA (s) |
| --- | ---: | ---: | ---: |
| Γ v1 coupled | 4.152 | 32.666 | 6.887 |
| Γ v1 diagonal | 4.461 | 32.358 | 6.835 |
| Γ XML coupled | 4.164 | 32.240 | 6.729 |
| Γ XML diagonal | 4.701 | 31.682 | 6.871 |
| 2³ v1 coupled | 15.953 | 85.996 | 16.054 |
| 2³ v1 diagonal | 17.264 | 95.869 | 16.673 |
| 2³ XML coupled | 16.360 | 88.909 | 15.832 |
| 2³ XML diagonal | 13.884 | 93.381 | 18.419 |

For coupled v1, CUDA was 4.74x faster than CPU at Γ and 5.36x faster than
CPU on the full mesh, but 1.66x slower than QE and 1.01x slower than QE
respectively. Neither backend meets the QE speed target.

## CPU Davidson projection and rotation

The CPU profile of the coupled 2³ case (`c-fcb07445-91f`) attributed 4,715
samples to generic complex GEMM. The replacement preserves the existing
Atomiverse Davidson solver's Rayleigh–Ritz operations: for
`g` plane waves, `s` subspace vectors and `b` retained bands, form
`V†(HV)` and rotate both `V` and `HV` by the first `b` eigenvectors `C`.
The work remains O(g s² + g s b). ZGEMM reads each contiguous basis vector
as a column. The projected upper triangle therefore appears in the lower
triangle of the row-major buffer. The rotations use ordinary transpose on
the row-major coefficient storage, not conjugate transpose, and write `VC`
and `(HV)C` directly into the wavefunction and residual buffers. The residual
is still `(HV)C − (VC)ε`; neither the Hamiltonian nor the stopping rule changes.

Tack `c-0a4ea50d-4a3` used one MPI rank, one OpenMP and one OpenBLAS thread
on an A100 job. Each total sums the four coupled cases (both encodings and
meshes) in one repeat, including process startup, UPF reading, SCF, forces
and stress. Discarding the cold repeat, the best of three totals was
172.522 s for CPU, 33.900 s for CUDA and 22.704 s for QE. The CPU path was
1.25x faster than the same-job baseline (215.812 s), but still 7.60x slower
than QE. CUDA was 5.09x faster than CPU and 1.49x slower than QE. All eight
cases and coupling differences passed on every repeat.

## CPU projector batches

Tack profile `c-b9807edf-f50` found 1,216 samples in generic complex GEMV
on the coupled 2³ mesh and 165 at Γ. Following the band batching in QE 7.6
`PW/src/add_vuspsi.f90` (`add_vuspsi`), the CPU Davidson solver now applies
each prepared projector block B to the newly appended columns Ψ in tiles
of at most eight. Two ZGEMMs form `C = B†Ψ` and `HΨ += D B C`. Each column
therefore receives the same nonlocal operator as before. The complex path
also handles Γ. For g modes, m magnetic channels and b new columns, work
is O(g m b) and scratch is at most 8m complex numbers. The local FFT still
uses one work buffer. No H image survives a change of Hamiltonian.

Tack `c-8bcdba49-213` used one MPI rank and one thread each for OpenMP and
OpenBLAS. Best of three warm coupled totals after a cold repeat: CPU
155.788 s, CUDA 34.045 s, QE 23.039 s. CPU was 1.04x faster than the
same-job baseline (162.285 s) but 6.76x slower than QE. Unchanged CUDA was
4.58x faster than CPU and 1.48x slower than QE. All eight cases passed
on all four repeats. Across both backends the largest absolute deviations
from live QE were below 1.415e-6 Ha, 3.182e-6 Ha/Bohr per force component
and 1.003e-6 eV/Å³ per stress component.

## Prepared projector transforms

In Tack profile `c-4c147adf-c8f`, FFTW led the coupled 2³ CPU run, but
593 samples were in radial mesh validation alone. Each 196-point projector
repeatedly checked the entire 1,510-point mesh. CPU and CUDA now share one
host transform per projector and k sphere in setup and virial preparation.
For the operator in QE 7.6 `upflib/init_us_1.f90:init_us_1` and
`PW/src/stres_us.f90:stres_us`, define `K_l(x) = j_l(x)/x^l` and prepare
`w_i = r_i^(l+1) beta_i` on the declared prefix. With `S` the existing
Jacobian-weighted Simpson rule including its even endpoint correction,

```
R(q)     = S[w_i K_l(q r_i)]
R′(q)/q  = S[w_i r_i² K′_l(q r_i)/(q r_i)]
```

The regular limits apply at zero. Only exactly equal `q = |G+k|` reuse
these two scalars. Setup uses `q^l R(q)`; Cartesian derivatives retain the
direction-dependent solid harmonics for each mode. For M mesh points,
K support samples, G modes and U distinct norms, expected work is
O(M + UK + G) with O(K + U) scratch. No interpolation or support trimming
is involved.

Tack `c-564cdfd5-92a` (A100, one MPI rank, one OpenMP and one OpenBLAS
thread) passed all eight cases on all four repeats. Best of three warm
coupled totals after one cold repeat: CPU 148.602 s, 1.05x faster than
the same-job baseline of 155.759 s; CUDA 26.565 s, 1.27x faster than
33.740 s and 5.59x faster than CPU. Against live QE 7.6 (22.706 s), CPU
was 6.54x slower than QE and CUDA was 1.17x slower than QE. Maximum absolute
errors across both backends were below 1.415e-6 Ha, 3.177e-6 Ha/Bohr per
force component and 1.003e-6 eV/Å³ per stress component.

## CPU Davidson correction projection

Tack profile `c-ac175ed8-3c9` recorded 1,963 samples in `DavidsonSolver::step`
on the coupled 2³ mesh, behind FFTW (3,073). For the complex Davidson
subspace expansion (QE 7.6 `KS_Solvers/Davidson/cegterg.f90`, `cegterg`),
Atomiverse keeps an orthonormal basis for its ordinary Ritz solve. Starting
with the normalized preconditioned residual `d`, each of two classical
Gram–Schmidt passes computes `c = V†d`, then `d ← d − Vc` using ZGEMV.
For orthonormal columns this removes the same span as successive scalar
projections. The second pass removes roundoff leakage. Each new band sees
all previously accepted columns, including those from the current sweep.
With g modes and s current columns each pass costs O(g s) work and O(s)
complex scratch. Neither the independence cutoff nor the solver tolerances
change.

Tack `c-baa97832-b4d` (A100, one MPI rank, one OpenMP and one OpenBLAS
thread) passed all eight cases on the cold and three warm repeats. The
best warm coupled CPU total was 137.941 s, 1.08x faster than the same-job
baseline of 148.367 s and 6.14x slower than QE (22.481 s). Unchanged CUDA
(26.490 s) was 5.21x faster than CPU and 1.18x slower than QE. Across both
backends maximum absolute live QE errors were below 1.415e-6 Ha,
3.177e-6 Ha/Bohr per force component and 1.003e-6 eV/Å³ per stress component.

## Attempt 2 — radial tables and CPU band solves

This revision supersedes the direct grid quadrature and full projected
matrix rebuild described above. The potentials, FFT grids, occupations,
electronic convergence criterion and final residual tests are unchanged.

QE 7.6 tabulates radial functions in `upflib/vloc_mod.f90`
(`init_tab_vloc`, `interp_vloc`) and uses atomic orbitals and beta functions
in `PW/src/atomic_wfc.f90` and `upflib/init_us_1.f90`. Here each smooth
integral uses a lazy uniform table with spacing h = 0.09/R, where R is the
last mesh radius of the particular integral, including each projector's
own prefix. For x = q/h, i = floor(x) and t = x − i, evaluate

```
F(q) ≈ Σ_{j=-5}^6 F((i+j)h) Π_{k=-5,k≠j}^6 (t-k)/(j-k).
```

Negative nodes use the parity of the integrand. Atomic orbitals have
parity (−1)^l, the density is even, and the smooth local value and its
derivative are even and odd respectively. Both regularized projector
quantities are even. The discrete Simpson sums at the nodes retain every
radial sample. The Fourier representation of j_l as an integral of
exp(iqrt) against a Legendre polynomial on [−1,1] bounds the twelfth
q derivative by R¹². Thus the interpolation remainder per unit absolute
quadrature weight is bounded by 0.09¹² times the absolute nodal product
divided by 12!, with an extra radius for a first derivative. The regularized
kernels have the same bound from the integral representation with weight
proportional to (1−t²)^l. The Coulomb pole is evaluated analytically at
the requested q. The finite zero mode never enters the screened table.
For M radial samples, N momenta and T visited nodes, work is O(MT + N)
at fixed stencil width and table storage is O(T). CPU and CUDA consume
the same host tables. The CPU Cartesian virial retains direct projector
quadrature as an independent check.

Following QE 7.6 `KS_Solvers/Davidson/cegterg.f90:cegterg`, a CPU Davidson
expansion retains the existing Hermitian block of V†HV and forms only
[V ΔV]†HΔV. For g modes, s expanded columns and a additions, projection
costs O(gsa + s²) per sweep including copying the old block. No block
survives a change to H. As in `PW/src/electrons.f90`, intermediate
diagonalization accuracy tracks SCF progress. In the restricted smeared
loop the next residual target in Ha is max(0.1 tol, min(1e−4, 0.01 d)),
where d is the previous unmixed density residual in native units and the
initial ceiling is 1e−4 Ha. A sweep can pass only at the original 0.1 tol
band target and with the original unmixed density test. The independent
final band solve and Hψ check remain in force.

For grids of fewer than 64 vectors the transform integrates each queried
momentum directly. In Tack `c-bdb8c531-49a`, constructing a stencil per
isolated momentum pushed the nine-vector packed-spin test past 10 s.
The direct path avoids that work without changing the test or timeout.
In `c-252a79bb-adc` the radial unit tests passed, then deliberately
removing odd parity in a disposable copy failed the interpolation test.

The clean verification uses the following commands after the disconnected
PW and CUDA configuration above, with one rank, one OpenMP thread and
one OpenBLAS thread. Each repeat uses fresh processes and QE scratch.
The direct v1 total sums the two coupled meshes in the same repeat.
XML and diagonal runs are separately timed controls.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake --build build/autodev --target atv_tests atv_tests_cuda upf_v1 upf_v1_cuda \
  test_cuda_planewave_internal_device_solver test_cuda_planewave_internal_frozen_operator_virial \
  test_cuda_planewave_internal_frozen_functional_virial -j14
ctest --test-dir build/autodev -R 'UpfReader|Davidson|PwFinalState|FrozenOperatorVirial|FrozenFunctionalVirial|DeviceBandSolver|RadialTable|PwRadialDerivatives|PwSetup|^PW\.' --no-tests=error --output-on-failure
python3 tools/qe_oracle/test_pin_nc_upf_v1.py
python3 regressions/pw/nc-upf-v1/check.py build/autodev/upf_v1 "$JOB/matched" --cuda build/autodev/upf_v1_cuda --repeats 2
```

Tack `pw-nc-upf-v1-cuda-verify2` (`c-afde80e5-829`, run
`c3150a3030c7467785f8d7425a26568f`) succeeded. All 100 scoped tests
passed, including the packed-spin test in 2.03 s, and both pin-parser
tests passed. All eight cases passed on both repeats against live QE
7.6 and between backends, including all coupling differences. Cold v1
errors for both backends were below 1.42e−6 Ha, 3.18e−6 Ha/Bohr and
1.01e−6 eV/Å³. The job's `results.json` holds component errors and hashes,
and `matched/{0,1}/pins.json` holds the corresponding live QE pins.

| Coupled v1 wall time | QE (s) | CPU (s) | CUDA (s) |
| --- | ---: | ---: | ---: |
| Cold Γ | 3.945 | 18.821 | 1.817 |
| Cold 2×2×2 | 7.936 | 30.833 | 5.460 |
| Warm Γ | 4.022 | 18.905 | 1.655 |
| Warm 2×2×2 | 7.729 | 30.744 | 5.402 |

On the warm coupled v1 total, CPU was 4.23x slower than QE. CUDA was
1.66x faster than QE and 7.03x faster than CPU. The CPU target remains
open. The CUDA advantage on the coupled decks does not extend to the
same margin on the diagonal controls. On the warm 2×2×2 v1 diagonal
control, CUDA took 6.298 s and QE took 6.865 s.

## Reusing initial vectors and covering large force arrays

QE 7.6 dispatches the band solve in `PW/src/c_bands.f90` to
`KS_Solvers/Davidson/{regterg,cegterg}.f90`. In the restricted smeared CPU
loop, the initial atomic or kinetic vectors depend on the fixed geometry,
k-sphere and band count. Let Q be the independent orthonormal columns
obtained from those vectors. Store Q once per local k-point for this SCF
run. Each new trial column v undergoes two sweeps of
`v ← v − q(q†v)` over Q and previously accepted trial directions. Drop
columns with squared norm below 1e−12. Rebuild deficient seed pools so
the kinetic top-up still follows the joint rank check. The span and
projection order are unchanged, including at band crossings. Every sweep
recomputes H on the full basis with its current potential. For G modes
and s seeds, copying Q costs O(Gs) per sweep and saves O(G log G + Gs²)
sorting and orthogonalization work after the first sweep.

For the phase derivative in QE `PW/src/force_us.f90:force_us`, write
`T = D B†Ψ` and `Sₐ = B† diag(Gₐ + kₐ) Ψ`. Each projector i on an atom
contributes `2 wₖ fₙ Im(conj(Tᵢₙ) Sₐᵢₙ)` to its force along a. CUDA
visits both the G × bands scaling array and the projectors × bands
reduction array with a grid stride. Each index has one owner even past
4,096 blocks of 256 threads. The two linear passes still cost
O((G + P) bands) for P projector columns, around the same cuBLAS
contraction. The unit case places all occupation in the last band beyond
both launch bounds and compares each axis to a centered displacement
of the three-band CPU reference.

### Four matched repeats

Tack job `c-b5fab0b6-935`, run `9d9c787128fa4b3b8f9584f0d1cfe0ef`,
succeeded on the A100. All 102 scoped CTests and two parser tests passed.
In the disposable copy, disabling seed storage left the pool empty and
disabling both grid strides returned zero instead of −0.00126043805
Ha/Bohr for the last band's x force. Both new tests failed as expected.

The standalone QE pass reproduced all eight archived pins exactly apart
from the raw output hashes. The matched command above used `--repeats 4`,
one rank, one OpenMP thread and one OpenBLAS thread. Each repeat passed
every energy, Cartesian force and Voigt stress comparison for both
encodings and both meshes, including CUDA against CPU and each backend's
coupled-minus-diagonal differences against QE. The cold positional cases
had absolute errors below 1.415e−6 Ha, 3.177e−6 Ha/Bohr and 1.003e−6
eV/Å³ against QE. The corresponding difference errors were below
3.15e−8 Ha, 4.74e−6 Ha/Bohr and 6.86e−7 eV/Å³. See `results.json` for
signed component errors and `matched/{0,1,2,3}/pins.json` for live pins.

Full process wall seconds in order from cold through three warm repeats,
including startup, reading, SCF, force and stress evaluation:

| Positional case | QE 7.6 | CPU | CUDA |
| --- | --- | --- | --- |
| Γ coupled | 3.871, 3.799, 3.807, 4.076 | 18.776, 18.754, 18.726, 19.555 | 1.816, 1.743, 1.705, 1.691 |
| Γ diagonal | 4.269, 4.179, 4.157, 4.182 | 19.809, 19.777, 19.790, 19.814 | 1.724, 1.742, 1.817, 1.757 |
| 2×2×2 coupled | 7.721, 7.700, 7.474, 7.737 | 29.914, 29.781, 30.027, 29.811 | 5.352, 5.380, 5.419, 5.456 |
| 2×2×2 diagonal | 6.633, 6.747, 6.743, 6.815 | 30.724, 30.842, 30.795, 30.696 | 6.194, 6.264, 6.309, 6.253 |
| Coupled total | 11.592, 11.499, 11.281, 11.813 | 48.690, 48.535, 48.753, 49.366 | 7.168, 7.124, 7.124, 7.148 |

On the final warm coupled total, CPU was 4.18x slower than QE. CUDA was
1.65x faster than QE and 6.91x faster than CPU. CPU remains below target
on both meshes. CUDA on the final warm 2×2×2 diagonal control was only
1.09x faster than QE.

## CUDA contraction over bands for strain

For the scalar NC contribution corresponding to QE 7.6
`PW/src/stres_us.f90:stres_us`, CUDA changes the order of the sums.
At each k point, write q = G + k, C = B†Ψ, T = DC and
F = diag(wₖ fₙ). The energy reduction also stores TF, including the
sign of each occupation. Once forces have consumed B, one complex FP64
GEMM overwrites it with A = Ψ(TF)†. The remaining contraction is

```
E = Re Tr(F C† T)
W_ab = δ_ab E + 2 Re Σ_Gi conj(A_Gi) p_Gi q_a
                         [R_i ∂_b h_i + (R′_i / |q|) q_b h_i].
```

Here B_Gi = p_Gi R_i h_i with p containing normalization and phase,
R the radial factor and h the real solid harmonic. The diagonal term
comes from volume normalization. At fixed fractional positions the
phase is strain invariant. Cyclic permutation of the trace gives the
same contraction as projecting each derivative against Ψ. One thread
handles each (G,i) entry in a grid-stride pass, sharing the phase and
three gradient entries across all nine Cartesian components before
block reduction. This preserves the full tensor for operator checks.
For G modes, P projector columns and b bands the strain step costs
one O(GPb) product and O(Pb + 9GP) scalar work, replacing nine O(GPb)
products. It reuses the existing GP and Pb scratch on the caller stream.

Tack job `c-0c7e7198-840` succeeded in `pw-nc-upf-v1-cuda-port-adjoint1`,
run `7f76600d54c245719b96a9d526bf8639`. All 103 scoped CTests and both
parser tests passed. Removing the occupation and k weights from TF in
the disposable source copy made the signed-band test fail on the first
virial entry (0.279464878 versus 0.283483215 Ha).

With one rank, one OpenMP thread and one OpenBLAS thread, one cold
repeat passed all eight live QE 7.6 cases, CUDA against CPU and the
coupling differences. The job's `results.json` records each component.

| Positional case | QE (s) | CPU (s) | A100 (s) |
| --- | ---: | ---: | ---: |
| Γ coupled | 3.873 | 18.819 | 1.789 |
| Γ diagonal | 4.251 | 20.212 | 1.700 |
| 2×2×2 coupled | 7.549 | 30.035 | 5.324 |
| 2×2×2 diagonal | 6.705 | 31.127 | 6.198 |

Across the coupled decks CUDA was 6.87x faster than CPU and 1.61x faster
than QE. CPU was 4.28x slower than QE. On the 2×2×2 diagonal control
CUDA was 1.08x faster than QE, below the target. These whole-process
times do not isolate the cost of the strain contraction.

## CPU restricted PBE quadrature

For the unpolarized gradient correction corresponding to QE 7.6
`PW/src/gradcorr.f90` (`gradcorr`), evaluate independent points of the
unchanged padded grid in xsimd batches. Write n for total density,
σ = |∇n|², kF = (3π²n)^(1/3), s² = σ/(4kF²n²) and t² = πσ/(16kF n²).
A single cube root supplies exchange, kF and the PW92 radius. At equal
spin densities the spin scaling factor is one and its first variation
vanishes. With ε from the paramagnetic PW92 channel, use

```
A = (β/γ)/(exp(-ε/γ) - 1)
u = A t², Q = 1 + u + u²
H = γ log(1 + (β/γ) t² (1+u)/Q)
f = n [-Cx n^(1/3) Fx(s²) + ε + H].
```

The density partial uses n ∂s²/∂n = −8s²/3, n ∂t²/∂n = −7t²/3 and
∂A/∂ε = A² exp(−ε/γ)/β. The flux is 2(∂f/∂σ)∇n. This gives the same
energy, potential and strain integrand as summing the two equal spin
channels. Whole batches mask vacuum below 1e−12 Bohr⁻³. The scalar
kernel handles the tail. For N points and vector width W the point
math takes O(N/W) batches, with O(N) scalar accumulation in grid order.
Energy density temporarily occupies the existing divergence buffer.

Tack job `c-581118b3-762` succeeded in `pw-nc-upf-v1-cpu-opt2-b3b8b974`
(run `f061b383d8204825b0a99ea25b327803`). One MPI rank, one OpenMP
thread and one OpenBLAS thread ran both versions in the same A100 pod.
The baseline profile attributed 1762 of 4695 Γ samples and 1461 of
7497 mesh samples to PBE exchange, correlation, PW92 G and cube roots.
The 16 scoped CTests and two parser tests passed before and after.
Job `c-a91e818d-d08` also passed all 16 XCBuilder tests.

All 32 comparisons per backend against live QE 7.6 passed, as did
CUDA against CPU and all coupling controls. Maximum CPU errors were
1.415e−6 Ha, 3.177e−6 Ha/Bohr and 9.928e−7 eV/Å³ across energy, every
force component and the six stress components.

Coupled positional decks in seconds, cold followed by three warm runs.
Each total pairs the two meshes from the same repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 18.857, 18.791, 18.799, 18.840 | 9.242, 9.222, 9.248, 9.315 | 3.776, 3.819, 4.068, 4.050 | 3.925, 1.713, 1.724, 1.681 |
| 2×2×2 | 30.084, 29.920, 30.080, 29.907 | 22.101, 22.064, 21.884, 21.875 | 7.578, 7.943, 7.591, 7.537 | 5.507, 5.904, 5.386, 5.498 |
| Total | 48.941, 48.711, 48.879, 48.747 | 31.342, 31.286, 31.132, 31.190 | 11.355, 11.762, 11.659, 11.586 | 9.432, 7.617, 7.109, 7.179 |

Best warm total CPU was 1.56x faster than the baseline and 2.69x
slower than QE. CUDA was 4.38x faster than CPU and 1.63x faster than QE.
The CPU speed target remains open.

## CPU pruned XC quadrature transforms

In the gradient correction corresponding to QE 7.6
`PW/src/gradcorr.f90` (`gradcorr`), the padded quadrature needs only
density-sphere Fourier inputs and outputs. Factor the forward transform
as Fz Fy Fx, with x contiguous. For base dimensions bx, by let
H = ceil(bx/2), K = ceil(by/2). After the real x transform, apply Fy
only for 0 ≤ h < H and Fz only there and for −K ≤ k < K. Negative k
wraps to the last K rows. Strict base-grid Nyquist exclusion places
every folded density mode in this box. Later axes never mix earlier
frequencies, so this projection gives exactly the requested coefficients.
Reverse the stages for the inverse with zero-filled off-sphere input.
FFTW executes directly on aligned quadrature scratch, consuming the
packed input. The quadrature dimensions, nonlinear point evaluations,
normalization and derivative operators are unchanged.

For padded dimensions X,Y,Z the work per transform is
O(XYZ log X + HYZ log Y + 2HKZ log Z). No extra field copies are needed
during execution. The baseline profile recorded at least 1,201 of 2,293
Γ samples and 2,877 of 5,449 mesh samples in FFTW across the full solve.

Tack job `c-e912a8a5-6b3` succeeded in `pw-nc-upf-v1-cpu-opt3-4cbab38b`
(run `7daa9bcc4300407cbef079c369919d25`). Both builds ran in the same
A100 pod with one MPI rank, one OpenMP thread and one OpenBLAS thread.
All 16 scoped CTests and both parser tests passed before and after.
Job `c-5f4b870c-79f` passed all 16 XCBuilder tests. All 32 comparisons
per backend against live QE 7.6, CUDA against CPU and the coupling and
encoding controls passed. Maximum CPU errors were 1.415e−6 Ha in free
energy, 3.177e−6 Ha/Bohr over force components and 9.928e−7 eV/Å³ over
six stress components.

Coupled positional decks in seconds, cold followed by three warm runs.
Totals pair the meshes within each repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 9.272, 9.246, 9.251, 9.234 | 6.824, 6.830, 6.851, 6.851 | 3.947, 3.784, 4.217, 3.761 | 2.123, 1.702, 1.667, 1.633 |
| 2×2×2 | 21.995, 21.958, 21.940, 21.900 | 19.056, 18.857, 18.982, 18.813 | 7.590, 7.478, 9.235, 7.633 | 5.436, 5.376, 5.429, 5.426 |
| Total | 31.267, 31.205, 31.191, 31.134 | 25.880, 25.687, 25.834, 25.665 | 11.536, 11.262, 13.452, 11.394 | 7.560, 7.078, 7.096, 7.059 |

Best warm CPU total was 1.21x faster than the baseline and 2.28x slower
than QE. CUDA was 3.64x faster than CPU and 1.60x faster than QE.
The CPU speed target remains open.

## CPU Davidson wavefunction transforms

QE 7.6 applies the local potential in real space in
`PW/src/vloc_psi.f90` (`vloc_psi`, called from `PW/src/h_psi.f90`).
For the reciprocal-space input and output restricted to the same sphere,

    (Vψ)[G] = Σ_G' V̂[G − G'] ψ[G'].

Subtract the minimum h and k of this sphere from both indices. This
translation leaves every difference unchanged, including modulo the FFT
dimensions. Equivalently, the phase multiplying the inverse transform
commutes with the pointwise potential and cancels on extraction. The
kinetic and projector terms still use the original G and Bloch k.

For grid X,Y,Z use H = min(X, 2 ceil(X/4)) and K = min(Y, 2 ceil(Y/4)).
Rebind the translated index map once per k-point solve. When the support
fits, the zero-padded inverse needs just HK z transforms, HZ y transforms
and YZ x transforms. Reverse these steps for the selected forward outputs.
Work per transform is O(HKZ log Z + HYZ log Y + XYZ log X), with O(G)
index storage and the existing full complex grid. Wider supports use the
full FFT. Measured plans are reused across k points and SCF iterations.
No symmetry, real-orbital assumption or band pairing is required.

Tack job `c-13cae374-a67` succeeded in `pw-nc-upf-v1-cpu-opt4-d736ada9`
(run `f8d8ad6c87724fec80ee086ac4add891`). FFTW accounted for at least
740 of 1,680 Γ samples and 2,564 of 4,716 mesh samples on the baseline.
Both builds used the same A100 pod, one MPI rank, one OpenMP thread and
one OpenBLAS thread. All 37 baseline and 38 candidate CTests passed,
including the new analytic test of changing Fourier supports on the
candidate. Both pin-parser tests passed. Each of CPU against live QE 7.6,
CUDA against QE and CUDA against CPU passed 32 comparisons. All coupling
and encoding controls passed. Maximum CPU errors against QE were
1.415e−6 Ha in free energy, 3.177e−6 Ha/Bohr over every force component
and 9.928e−7 eV/Å³ over six stress components.

Coupled v1 seconds, cold then three warm repeats, with totals paired by repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 6.848, 6.904, 6.864, 6.844 | 6.314, 6.324, 6.321, 6.305 | 3.790, 3.895, 3.767, 3.869 | 1.675, 1.688, 1.709, 1.748 |
| 2×2×2 | 19.146, 19.173, 19.023, 18.933 | 15.074, 15.078, 14.965, 15.036 | 7.666, 8.301, 7.649, 7.570 | 5.388, 5.391, 5.514, 5.441 |
| Total | 25.994, 26.077, 25.888, 25.777 | 21.388, 21.402, 21.286, 21.341 | 11.456, 12.196, 11.416, 11.439 | 7.063, 7.079, 7.223, 7.189 |

Best warm CPU total was 1.21x faster than the baseline and 1.86x slower
than QE. CUDA was 3.01x faster than CPU and 1.61x faster than QE.
The CPU target remains open.

## Paired CPU Davidson transforms at time-reversal invariant k

The starting points are QE 7.6 `PW/src/vloc_psi.f90` (`vloc_psi`) and
`KS_Solvers/Davidson/cegterg.f90` (`cegterg`). On the coupled positional
decks, FFTW took at least 635 of 1,552 Γ samples and 1,681 of 3,720
2×2×2 samples in the round-five CPU baseline.

For a real scalar potential and reciprocal 2k, define

    p(G) = −G − 2k,    (Jc)[G] = conj(c[p(G)]).

The Bloch phase is included in p. Conjugating exp(i(G+k)·r) replaces
G+k by p(G)+k. Both the kinetic diagonal and the projected local potential
commute with J. For each integer axis a closed sphere has constant pair
sum min + max. Check every reflected index, Cartesian wavevector and
kinetic energy, and require the normalized conjugacy error of every
projector and initial basis vector to be at most 1e−13. If these checks
fail, use the complex solver. Keep all k points, weights and coefficients.

For Ja=a and Jb=b, compute y=(T+V)(a+i b) with the existing translated
FFT. Extract (y+Jy)/2 and (y−Jy)/(2i) into the two output columns.
Self partners give the real and imaginary parts. Apply an odd last
column separately and add the usual KB contraction to the unpacked
columns. A block of m columns now takes ceil(m/2) transform pairs and
O(mG) packing work for G modes. The index lookup uses O(N+G) work and
storage for grid size N, once per solve. No extra FFT grids are needed.

Conjugate atomic seed noise, real symmetric Ritz diagonalization and
real rotations of the interleaved coefficients keep the basis J-invariant
even in degenerate eigenspaces. Project out antisymmetric roundoff after
orthogonalization. In the free-electron limit the preconditioned residual
can be exactly the negative Ritz vector. If projection drops that direction,
retry the unpreconditioned residual with the same two passes and rank
threshold. The zone-boundary unit case exposed this failure in Tack job
`c-1f4e4e17-8d5` after the disabled-pairing negative control failed as
expected. The second eigenvalue was 0.684068 instead of 0.125 Ha.

Tack job `c-a848f280-76f` succeeded in `pw-nc-upf-v1-cpu-opt5-d8db10da`
(run `6e7e41d8dff3412cb941a02aee492532`). Both builds used the same A100
pod with one MPI rank, one OpenMP thread and one OpenBLAS thread. All
38 baseline and 39 candidate CTests passed, including the corrected
doublet on the candidate. Both parser tests passed. The two invocations
of `check.py` with `--repeats 2` passed all 32 comparisons each for CPU
against live QE 7.6, CUDA against QE and CUDA against CPU, plus all
coupling and encoding controls. Maximum candidate CPU errors against QE
were 1.415e−6 Ha in free energy, 3.177e−6 Ha/Bohr across force components
and 9.928e−7 eV/Å³ across the six stress components.

Coupled positional decks in seconds, cold then three warm runs. Totals
pair the meshes within each repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 6.306, 6.286, 6.341, 6.367 | 5.859, 5.866, 5.847, 5.856 | 3.895, 3.832, 3.712, 3.818 | 1.658, 1.781, 1.725, 1.734 |
| 2×2×2 | 14.998, 15.013, 15.098, 15.015 | 12.293, 12.697, 12.273, 12.219 | 7.557, 7.520, 7.532, 7.535 | 5.414, 5.403, 5.333, 5.444 |
| Total | 21.303, 21.299, 21.439, 21.382 | 18.152, 18.563, 18.120, 18.075 | 11.452, 11.352, 11.244, 11.353 | 7.072, 7.185, 7.058, 7.178 |

The best warm CPU total was 1.18x faster than the baseline and 1.61x
slower than QE. CUDA was 2.56x faster than CPU and 1.59x faster than
QE. The CPU speed target remains open.

## CPU restricted PBE predictor quadrature

In Tack job `c-4930794e-b63`, FFTW accounted for at least 544 of 1,436
Γ samples and 1,095 of 3,029 mesh samples. The restricted PBE point kernel
alone added 316 and 269 samples. The following density predictor reduces
both costs. Its starting points are the inexact SCF iterations of QE 7.6
`PW/src/electrons.f90` (`electrons`) and the gradient contribution in
`PW/src/gradcorr.f90` (`gradcorr`). The quadrature schedule is specific
to Atomiverse.

For the restricted smeared PBE solve, let Q be the integration grid and
P the unchanged density sphere. At each iterate evaluate

    n_Q = F_Q⁻¹ P n,    ∇n_Q = F_Q⁻¹ iG P n,
    V_Q = P [F_Q f_n − iG · F_Q f_∇n],

where the forward transform includes 1/|Q| and f is the PBE energy
density at the interpolated density and gradient. During prediction use
the existing even-rounded 3/2 grid (64³ here). This preserves every
input Fourier mode but changes nonlinear quadrature error. Point work
is O(|Q|) and transform work at most O(|Q| log |Q|), with about 13%
as many predictor points as on the full 126³ grid. No new plans or
buffers are required.

Switch permanently to full quadrature when the unmixed density residual
falls to 1e−7, the next band solve requires full accuracy, or half the
iteration budget is spent, whichever happens first. Keep the Pulay
history as an initial approximation. Only a full-grid iteration with
the final band target can pass the ordinary density test. Thus the
accepted fixed-point equation, free energy including −TS, forces and
stress use the original full quadrature. Custom stages or criteria
retain full quadrature throughout.

Waiting until 1e−8 increased mesh iterations from 26 to 33. In the CPU
threshold sweep (`c-c055a8e8-8b0`), 1e−4, 1e−5, 1e−6 and 1e−7 took
31/26, 31/25, 29/29 and 26/26 iterations (Γ/mesh). The last gave the
lowest combined time. In `c-3b6baf11-a46`, forcing full quadrature
during prediction failed the independent near-Nyquist energy test as
expected. Restoring the selector passed all 17 XCBuilder tests.

Final Tack job `c-1ddbed60-c0a` succeeded in
`pw-nc-upf-v1-cpu-opt6-0c8decae-final` (run
`c70a7c8056474c8ba2a1bea5e46ea39a`). Baseline and candidate shared
one A100 pod, one MPI rank, one OpenMP thread and one OpenBLAS thread.
All 44 baseline and 45 candidate CTests and both parser tests passed.
The two runs of `check.py --repeats 2` per build passed every live
QE 7.6, CPU, CUDA, encoding and coupling comparison. Maximum candidate
CPU errors against QE over 32 comparisons were 1.415e−6 Ha in free energy,
3.177e−6 Ha/Bohr across forces and 9.928e−7 eV/Å³ across six stress
components.

Coupled positional timings in seconds, cold then three warm repeats.
Totals combine Γ and mesh within each repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 5.862, 5.869, 5.878, 5.869 | 3.752, 3.752, 3.745, 3.747 | 3.841, 3.796, 3.901, 3.820 | 1.976, 1.681, 1.755, 1.666 |
| 2×2×2 | 12.258, 12.268, 12.258, 12.495 | 10.992, 11.034, 11.020, 11.068 | 7.504, 7.478, 7.520, 7.542 | 5.366, 5.357, 5.456, 5.395 |
| Total | 18.120, 18.136, 18.137, 18.363 | 14.744, 14.785, 14.765, 14.814 | 11.345, 11.274, 11.421, 11.362 | 7.342, 7.038, 7.211, 7.061 |

Best warm CPU total was 1.23x faster than baseline and 1.31x slower
than QE. CUDA was 2.10x faster than CPU and 1.60x faster than QE.
The CPU speed target remains open.

## CPU Cartesian projector derivatives on the radial table

In round seven the CPU profile counted 165 of 2,730 mesh samples in
`regularized_bessel_jet` alone (49 of 903 at Γ). FFTW was the largest
cost, with at least 971 and 326 samples respectively. In a disposable
Davidson experiment (`c-2697b084-ceb`), the smooth denominator from QE
7.6 `PW/src/g_psi.f90` (`g_psi`) at 0.5 Ha only reduced mesh FFT pairs
from 4,957 to 4,898. The solver is unchanged.

The CPU nonlocal stress now uses the same 12-node radial interpolation
as projector setup and CUDA. For the operator in QE 7.6
`upflib/init_us_1.f90` (`init_us_1`) and `PW/src/stres_us.f90`
(`stres_us`), let **q** = **G** + **k**, q = |**q**| and
Hₗₘ(**q**) = qˡ Yₗₘ(**q**/q), evaluated as a Cartesian polynomial.
With the regularized Simpson integrals R and R′/q defined above,

    Bₗₘ = R Hₗₘ
    ∂ᵦ Bₗₘ = R ∂ᵦ Hₗₘ + (R′/q) qᵦ Hₗₘ.

Only R and R′/q depend solely on the radius. Interpolate both even
functions, including their regular limits at zero, then evaluate each
polynomial and its gradient at the original vector. The strain contraction
with qₐ, atom phase, volume term, full coupling matrix and signed band
weights are unchanged. For K prefix samples, U unique radii, T visited
table nodes and G modes, work per projector changes from O(KU + G) to
O(KT + G) with O(K + T) scratch beyond the output. Grids below 64 modes
retain direct integration.

Tack job `c-f1d0f297-42a` confirmed that removing the slope fails the
shifted-grid test. With the slope restored, all 28 radial and virial tests
passed, including comparison of s, p and d values and every Cartesian
gradient component against direct quadrature to 1e−12.

Tack job `c-02c2ce36-1c1` succeeded in
`pw-nc-upf-v1-cpu-opt7-81ff8e09`, run `e74460a7726a4e4c8598d731e5d1668c`.
Both builds shared one A100 pod, one MPI rank, one OpenMP thread and
one OpenBLAS thread. All 40 baseline and 45 candidate CTests passed,
as did both parser tests for each build. Two runs of
`check.py --repeats 2` per build passed all encoding and coupling controls
and all 32 comparisons each of CPU with live QE 7.6, CUDA with QE and
CUDA with CPU. Maximum CPU errors against QE were 1.415e−6 Ha in free
energy, 3.177e−6 Ha/Bohr across force components and 9.928e−7 eV/Å³
across the six stress components.

Coupled positional timings in seconds, cold then three warm runs.
Totals pair Γ and mesh within each repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 3.833, 3.750, 3.730, 3.711 | 3.697, 3.686, 3.698, 3.674 | 3.894, 4.289, 4.023, 4.046 | 1.655, 1.642, 1.643, 1.648 |
| 2×2×2 | 11.026, 11.051, 11.428, 11.265 | 10.641, 10.508, 10.519, 10.538 | 7.844, 7.672, 7.672, 7.734 | 5.441, 5.411, 5.473, 5.404 |
| Total | 14.859, 14.801, 15.158, 14.976 | 14.339, 14.193, 14.216, 14.211 | 11.738, 11.962, 11.695, 11.780 | 7.096, 7.053, 7.115, 7.052 |

Best warm CPU total was 1.04x faster than baseline and 1.21x slower
than QE. CUDA was 1.66x faster than QE and 2.01x faster than CPU overall,
but only 1.94x faster than CPU on the mesh. The CPU target remains open.

## CPU Davidson predictors from retained Ritz vectors

Round eight sampled FFTW in at least 325 of 886 Γ samples and 1,040
of 2,616 mesh samples. To reduce applications of the local potential in
the band solve (QE 7.6 `PW/src/c_bands.f90`, `c_bands`, and
`KS_Solvers/Davidson/cegterg.f90`, `cegterg`), use the previous SCF
Ritz block from the same k point and geometry for intermediate restricted
smeared SCF iterations. For b bands, reorthogonalize the block twice to
obtain U, recompute W = H[current density] U, and diagonalize U†W.
For each Ritz pair (c, ε), check ‖Wc − εUc‖. The first residual limit
of 0.01 Ha is a heuristic for retrying with the independent pool.
Rank loss, stalled expansion or exhausting the predictor budget also
trigger enrichment. The ordinary residual tolerance still applies.

For s independent seeds and G modes, a successful prediction saves s
initial Hamiltonian applications and O(Gsb) projection work, retaining
O(Gb²) reorthogonalization. A crossing can leave an excited invariant
subspace with zero residual. All potentially accepting sweeps, the last
allowed sweep and solves with user stages or criteria therefore use the
full independent pool. The final density, occupations, free energy and
derivatives retain their original definitions.

Tack job `c-183ad8f7-d78` confirmed the new test fails without the retry
and passed 33 tests after restoration. Job `c-ab90359c-75d` in
`pw-nc-upf-v1-cpu-opt8-6ea48b9a` ran both builds on one A100 pod with
one MPI rank, one OpenMP thread and one OpenBLAS thread. All 40 baseline
and 46 candidate CTests and both parser tests per build passed. Two
`check.py --repeats 2` runs per build passed all encoding and coupling
controls and all 32 comparisons each of CPU with live QE, CUDA with QE
and CUDA with CPU. Maximum CPU errors against QE were 1.415e−6 Ha in
free energy, 3.177e−6 Ha/Bohr across force components and 9.928e−7
eV/Å³ across the six stress components.

Coupled positional timings in seconds, cold then three warm runs.
Totals pair Γ and mesh within each repeat.

| Mesh | CPU before | CPU after | QE after | CUDA after |
| --- | --- | --- | --- | --- |
| Γ | 3.702, 3.694, 3.691, 3.687 | 3.650, 3.685, 3.639, 3.664 | 4.014, 3.943, 3.937, 3.940 | 1.635, 1.664, 1.615, 1.620 |
| 2×2×2 | 10.619, 10.772, 10.494, 10.559 | 10.031, 10.034, 9.999, 9.997 | 7.642, 7.731, 7.669, 7.615 | 5.424, 5.376, 5.356, 5.413 |
| Total | 14.321, 14.466, 14.185, 14.246 | 13.681, 13.719, 13.638, 13.662 | 11.657, 11.675, 11.607, 11.554 | 7.059, 7.041, 6.970, 7.033 |

Best warm CPU total was 1.04x faster than baseline and 1.18x slower
than QE. CUDA was 1.66x faster than QE and 1.96x faster than CPU.
The CPU versus QE and CUDA versus CPU targets remain open.

## Weighted density transforms and CUDA band batches

The density observable is the weighted band sum in QE 7.6
`PW/src/sum_band.f90` (`sum_band`). For a closed integer support let
S be the componentwise sum of the extrema. If both columns obey
u[S−G] = conj(u[G]) and v[S−G] = conj(v[G]), their inverse transforms
share the phase exp(i S·r/2) times real amplitudes. A common translation
of the Fourier support preserves this property. For positive occupations
f and g the CPU therefore accumulates

    ρ += (w/Ω) |IFFT(√f u + i √g v)|²
       = (w/Ω) (f |IFFT(u)|² + g |IFFT(v)|²).

This saves one inverse transform per eligible pair for O(G) work.
The density uses the pruned transform described above. Full-grid complex
plans for wide supports and isolated H applications use FFTW_ESTIMATE.
The reflection check is exact and independent of the projector gauge.
Negative weights, unmatched columns and odd tails retain their own
transforms. Zero occupations contribute nothing.

For the local operator in QE 7.6 `PW/src/vloc_psi.f90` (`vloc_psi`),
CUDA applies FFT[Veff IFFT(Ψ)]/N to contiguous blocks of four, two or
one columns. Each cuFFT transform has its own N-element grid. The second
launch dimension selects the column, sharing the mode map, potential and
kinetic diagonal. The cost remains O(b N log N) for b columns, with
at most four grids plus plan workspaces. The NC projector GEMMs still
span the entire block. In the Davidson expansion corresponding to
`KS_Solvers/Davidson/cegterg.f90` (`cegterg`), CUDA normalizes accepted
corrections directly into the next available basis column. This removes
one O(G) device copy per acceptance. Projection still uses two passes
and the same three norm thresholds. The solver still reads acceptance
flags and projected eigenvalues on the host.

Tack job `c-4f7860f0-225` generated the eight live QE 7.6 pins under
`pw-nc-upf-v1-both-a2-implement`, run `596818988b8e4e2eabd58900c1850feb`.
Only output hashes changed. Baseline coupled v1 took 11.843 s for QE,
13.687 s for CPU and 7.273 s for CUDA. The job was cancelled when
preserved source timestamps caused the incremental build to reuse
baseline objects. No candidate evidence comes from that build.

Clean Tack job `c-5e45bead-2f7` succeeded in
`pw-nc-upf-v1-both-a2-implement-clean`, run
`519235cf3ae440248d738e83046ff889`. All 111 scoped CTests and both
parser tests passed. Substituting equal occupation factors, reusing
the first input column and rejecting all Davidson corrections each
failed its targeted test. The three passed after restoration and rebuild.

Four repeats of all eight cases passed on one A100, one MPI rank,
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. Maximum absolute errors
over 32 direct comparisons per row and 16 coupled-minus-diagonal
comparisons per backend follow. Forces and stresses cover six entries each.

| Comparison | Free energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: |
| CPU vs QE | 1.415e-6 | 3.177e-6 | 9.928e-7 |
| CUDA vs QE | 1.415e-6 | 3.092e-6 | 1.003e-6 |
| CUDA vs CPU | 3.721e-11 | 8.555e-8 | 5.696e-8 |
| CPU difference vs QE | 3.147e-8 | 4.728e-6 | 6.860e-7 |
| CUDA difference vs QE | 3.146e-8 | 4.740e-6 | 6.846e-7 |

Fresh process wall seconds for positional UPF, cold then three warm
samples, including startup, input, SCF, forces and stress.

| Case | QE | CPU | CUDA |
| --- | --- | --- | --- |
| Γ coupled | 3.806, 3.764, 3.760, 3.793 | 3.549, 3.554, 3.551, 3.576 | 1.713, 1.492, 1.654, 1.479 |
| Γ diagonal | 4.155, 4.203, 4.217, 4.325 | 3.840, 3.821, 3.814, 3.845 | 1.687, 1.590, 1.623, 2.114 |
| 2×2×2 coupled | 7.729, 7.641, 7.571, 7.652 | 9.534, 9.604, 9.579, 9.753 | 4.873, 4.946, 4.946, 4.956 |
| 2×2×2 diagonal | 6.713, 6.661, 6.788, 6.628 | 10.357, 10.224, 10.284, 10.260 | 5.648, 5.744, 5.673, 5.626 |
| Coupled total | 11.535, 11.405, 11.331, 11.445 | 13.084, 13.158, 13.130, 13.329 | 6.587, 6.438, 6.600, 6.435 |

Comparing each engine's best warm coupled total, CPU was 1.16x slower
than QE. CUDA was 1.76x faster than QE and 2.04x faster than CPU.
CUDA was 2.40x faster than CPU at Γ and 1.94x faster than CPU on
the coupled mesh. The CPU target and mesh speed target remain open.

## CUDA force and strain from one band contraction

The position derivative in QE 7.6 `PW/src/force_us.f90:force_us` and
the cell derivative in `PW/src/stres_us.f90:stres_us` use the same
nonlocal energy. With the full symmetric coupling D, define C = B†Ψ,
T = DC, and A = Ψ diag(wₖ fₙ) T† as in the strain derivation above.
For a column i on atom I, ∂B_Gi/∂R_Ia = −i q_a B_Gi. Differentiating
both projector factors in the energy gives

    F_Ia = −2 Re Σ_{G,i∈I} conj(A_Gi) (−i q_a B_Gi)
         =  2 Σ_{G,i∈I} q_a Im(conj(B_Gi) A_Gi).

One FP64 complex GEMM overwrites B with A after projection. Each CUDA
block spans contiguous G entries of one projector column. It reconstructs
B from the same phase, radial value and solid harmonic used for strain.
The imaginary part supplies all three forces while the real contraction
supplies the full cell tensor. CUB reduces each Cartesian force within
the block before one atomic addition per axis to the owning atom.
Both grid dimensions stride over excess entries. Force-only calls omit
radial slopes and the tensor reduction. Signed occupations enter A once.

For G modes, P columns and b bands, the joint derivative after projection
costs one O(GPb) product and O(Pb + GP) scalar work. This removes three
additional O(GPb) force products and the 16 Gb bytes used to store one
complex q_a Ψ array. The derivative kernels and GEMM enqueue on the
caller stream with no allocation or host readback. The surrounding
Davidson solver still reads back Ritz values and acceptance flags.

Tack job `c-3909fce5-6ac` succeeded in
`pw-nc-upf-v1-cuda-port-adjoint`, run `daaee840e45846ebb000f1068f11877f`.
All 23 scoped CUDA tests passed before and after reversing the force
sign and restoring the source. With the sign reversed, the signed-band
test reported −0.00554342459 versus +0.00554342459 Ha/Bohr from the CPU
energy derivative. Both QE parser tests passed.

The A100 job used one MPI rank, OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
Both repeats passed all eight live QE 7.6 cases, including positional and
XML UPF, full and diagonal D, Γ and the 2×2×2 mesh. CPU and CUDA each
matched QE and each other within 1e-5 Ha in free energy, 1e-4 Ha/Bohr
in every force component and 2e-3 eV/Å³ in all six stress components.
The coupled-minus-diagonal controls passed the same limits against QE.
The job's `results.json` records each component error and input hash.

Fresh-process wall seconds for coupled positional UPF, cold then warm,
including input, SCF, forces and stress.

| Mesh | QE | CPU | CUDA |
| --- | --- | --- | --- |
| Γ | 3.932, 3.929 | 3.538, 3.539 | 1.652, 1.478 |
| 2×2×2 | 7.707, 7.752 | 9.598, 9.550 | 4.862, 4.904 |
| Total | 11.638, 11.682 | 13.136, 13.089 | 6.514, 6.382 |

On the warm total CUDA was 2.05x faster than CPU and 1.83x faster
than QE. CPU was 1.12x slower than QE. CUDA was 2.40x faster than
CPU at Γ and 1.95x faster than CPU on the coupled 2×2×2 mesh.
The CPU and mesh speed targets remain open.

## CPU band-grid support in restricted smeared SCF

The baseline profile at `ea823d0e3` attributed at least 283 Γ and 828
2×2×2 samples to FFTW, the largest group on each mesh. For the local
operator in QE 7.6 `PW/src/vloc_psi.f90` (`vloc_psi`), the requested
coefficients satisfy

    (Vψ)(G) = Σ_G' V(G − G') ψ(G').

For each lattice axis let M be the larger of the maximum absolute
density index and the widest index span (max minus min) of any one
k-sphere. Both the potential support and every queried difference lie
in [−M,M]. They map injectively modulo N for N > 2M. Choose the smallest
even such length with prime factors 2, 3 and 5 if it shortens the setup
grid. Otherwise retain the original length. This gives 40³ for the band
solve on these decks. Each new potential is transformed once for all k
points. The density grid remains 42³, with unchanged XC quadrature,
projectors, final residual checks and derivatives. Scanning the indices
costs O(Gρ + Σₖ Gₖ) once. For N grid points the band transforms cost
O(N log N) per orbital pair with O(N) scratch.

Tack job `c-db1541e5-5fe` in `pw-nc-upf-v1-both-opt1-ea823d0e3`
ran both versions in one A100 pod with one MPI rank and one thread each
for OpenMP and OpenBLAS. Baseline timings ran the CPU executable directly
on the coupled v1 file. Two candidate runs of `check.py --repeats 2`
used live QE 7.6 and both backends. All 24 CTests and two parser tests
passed. The job failed during aggregation because profiling added log
lines to the JSON stream. Job `c-bae670eb-020` in the sibling directory
with suffix `-pins` succeeded using the original records. All four pin
sets matched the archive except raw-output hashes. All 32 comparisons
each of CPU against QE, CUDA against QE and CUDA against CPU passed,
including all encoding and coupling controls. Maximum CPU errors against
QE were 1.415e−6 Ha, 3.177e−6 Ha/Bohr and 9.928e−7 eV/Å³ over free
energy, every force component and six stress components respectively.

Fresh process wall seconds, cold then three warm samples, paired by repeat.

| Mesh | CPU before | CPU after | QE | CUDA |
| --- | --- | --- | --- | --- |
| Γ | 3.527, 3.529, 3.528, 3.548 | 3.788, 3.885, 3.656, 3.654 | 3.882, 3.749, 3.885, 3.847 | 1.870, 1.504, 1.712, 1.655 |
| 2×2×2 | 9.529, 9.615, 9.527, 9.536 | 9.071, 9.017, 9.048, 9.000 | 7.828, 7.622, 7.652, 8.226 | 4.864, 4.834, 4.846, 4.861 |
| Total | 13.056, 13.144, 13.055, 13.084 | 12.859, 12.902, 12.704, 12.654 | 11.709, 11.371, 11.537, 12.073 | 6.734, 6.339, 6.559, 6.515 |

Best warm CPU was 1.03x faster than baseline overall, with a 0.125 s
regression at Γ and a 0.526 s saving on the mesh. CPU was 1.11x slower
than QE. CUDA was 1.79x faster than QE. Its 6.33854 s narrowly missed
the 6.32696 s limit for running 2.00x faster than CPU.

## CPU correction to intermediate PBE quadrature

Tack job `c-f6289ee4-c7d` on `6aedb9ddc` found at least 330 Γ and
699 mesh samples in FFTW. Restricted PBE batches and point virials
together accounted for another 250 and 263 samples. To reduce both
costs in the SCF loop corresponding to QE 7.6 `PW/src/electrons.f90`
(`electrons`) and `PW/src/gradcorr.f90` (`gradcorr`), Atomiverse uses
a first-order correction to the smaller-grid predictor described above.

Let ΔE = E_full − E_small and ΔV = V_full − V_small. At the first
predictor density n₀ after the unmixed residual reaches 1e−7, evaluate
both grids and use the full result. For subsequent predictions use

    E(n) = E_small(n) + ΔE(n₀) + Ω Re Σ_G (n(G) − n₀(G))* ΔV(n₀,G)
    V(n) = V_small(n) + ΔV(n₀).

The potential is the derivative of this approximate energy under the
density-sphere inner product. The constant term absorbs the n₀ contraction.
After one extra small-grid evaluation, each corrected sweep replaces
full-grid transforms and PBE evaluation with small-grid work plus O(Gρ)
time and storage. The correction expires permanently when the band target
reaches full accuracy or half the iteration budget is spent. Only an
uncorrected full-grid sweep can converge. The final energy including −TS,
forces and virial use the original full-grid functional. Custom stages
and criteria continue to bypass prediction.

Job `c-f6289ee4-c7d` succeeded in `pw-nc-upf-v1-both-opt2-6aedb9ddc`
(run `d9292788e17b4d2993aa912bf8461c9d`). Baseline and candidate ran in
one A100 pod with one MPI rank, OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
The baseline executable ran directly on the two coupled positional decks.
Two candidate invocations of `check.py --repeats 2` ran both backends
and live QE 7.6. All 24 CTests, two parser tests and four archived pin
checks excluding output hashes passed. All 32 comparisons per pairing
and all coupling and encoding controls passed. Maximum CPU errors against
QE were 1.415e−6 Ha, 3.177e−6 Ha/Bohr and 9.928e−7 eV/Å³ over free
energy, all forces and all six stress components.

Fresh process wall seconds, cold then three warm runs. Each total pairs
the two meshes within a repeat.

| Mesh | CPU before | CPU after | QE | CUDA |
| --- | --- | --- | --- | --- |
| Γ | 3.631, 3.610, 3.621, 3.613 | 2.866, 2.890, 2.902, 2.884 | 3.791, 3.864, 3.795, 3.804 | 1.865, 1.524, 1.660, 1.500 |
| 2×2×2 | 8.921, 8.981, 8.953, 8.970 | 8.177, 8.209, 8.177, 8.143 | 7.701, 7.651, 7.572, 7.466 | 4.991, 4.951, 4.927, 4.934 |
| Total | 12.551, 12.591, 12.574, 12.583 | 11.043, 11.099, 11.079, 11.027 | 11.491, 11.515, 11.366, 11.271 | 6.856, 6.476, 6.588, 6.434 |

Best warm CPU was 1.14x faster than baseline and 1.02x faster than QE.
CUDA was 1.75x faster than QE and 1.71x faster than CPU. CPU still needs
to run 1.20x faster than QE and CUDA 2.00x faster than CPU.

## CPU trial band accuracy and full-grid handoff

On 3f083517d, sampling the coupled positional inputs attributed at least
227 Γ and 625 mesh samples to FFTW. Restricted PBE batches and point
virials added 155 and 141 samples. The restricted smeared SCF loop
(QE 7.6 `PW/src/electrons.f90`, `electrons`, and
`KS_Solvers/Davidson/cegterg.f90`, `cegterg`) now uses the same numerical
ratio for trial and final band targets. For previous unmixed density
residual d in native units and density tolerance τ, the next band
residual target in Ha is

    η = max(τ/10, min(1e−4, d/10)).

This replaces d/100. With the ceiling inactive, the solver now starts
full refinement at d ≤ τ instead of d ≤ 10τ. Each avoided local
Hamiltonian transform pair saves O(N log N) on an N-point band grid.
Deferring full quadrature also reduces the number of large PBE transforms.
The predictor cannot accept a solution. Acceptance still requires full
quadrature, independent seed enrichment, the original final band target
and a fresh unmixed density test. Final occupations, free energy including
−TS, force and stress assembly and the independent Hψ check are unchanged.

Tack A100 job `c-c0efb7b5-4c2` in `pw-nc-upf-v1-both-opt3-3f083517d`
ran one MPI rank with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
All 24 scoped CTests and both parser tests passed. Two runs of
`check.py --repeats 2` passed all 32 comparisons per pairing and all
coupling and encoding controls. Maximum CPU errors against live QE were
1.415e−6 Ha, 3.182e−6 Ha/Bohr and 9.928e−7 eV/Å³ across energy, all
forces and six stress components. The job failed at the subsequent
archive diff. In additional/1, QE's Γ v1 diagonal forces differed by
at most 2.5e−8 Ha/Bohr. Job `c-3ed94212-507` in the sibling directory
with suffix `-pins` succeeded. All 32 live records met tolerance, 31
matched exactly excluding output hashes, and a fresh QE run reproduced
the remaining archived record exactly excluding its output hash.

Fresh process seconds, first run then three warm runs. Totals pair
meshes within each repeat. The baseline used the coupled v1 decks directly.

| Mesh | CPU before | CPU after | QE | CUDA |
| --- | --- | --- | --- | --- |
| Γ | 2.897, 2.899, 2.919, 2.908 | 2.611, 2.623, 2.607, 2.611 | 3.921, 3.933, 3.852, 3.763 | 1.733, 1.525, 1.472, 1.919 |
| 2×2×2 | 8.145, 8.163, 8.160, 8.197 | 6.866, 6.906, 6.898, 6.908 | 7.535, 7.489, 7.440, 7.553 | 4.960, 4.902, 5.478, 5.442 |
| Total | 11.042, 11.062, 11.079, 11.104 | 9.477, 9.529, 9.505, 9.519 | 11.457, 11.422, 11.292, 11.316 | 6.693, 6.427, 6.949, 7.361 |

Best warm CPU was 1.16x faster than baseline and 1.19x faster than QE.
CUDA was 1.76x faster than QE and 1.48x faster than CPU. The targets
of CPU running 1.20x faster than QE and CUDA running 2.00x faster than
CPU remain open.

## CUDA Davidson restart for restricted smeared SCF

The A100 profile in Tack job `c-85bc83db-2b1` on `11c8c9f9a` measured
30 Γ solves (330 sweeps, 0.643 s) and 192 mesh solves (2,060 sweeps,
3.356 s). Applying H, forming the projected Hamiltonian and diagonalizing
it consumed 1.778 s on the mesh through the eigenvalue readback. Timings
below use fresh processes without instrumentation.

Following the SCF and band loops in QE 7.6 `PW/src/electrons.f90`
(`electrons`), `PW/src/c_bands.f90` (`c_bands`) and
`KS_Solvers/Davidson/cegterg.f90` (`cegterg`), reuse coefficients from
the previous iteration at the same k point. The existing device cache
already holds them for the occupation pass. Start with the independent
atomic or kinetic seeds S even when the cached Ritz vectors U are exact
eigenvectors. A crossing can put a lower root outside span(U).

For each column u of U, project twice with u ← u − V(V†u), starting
with V = S and appending normalized independent columns. Recompute HV
with the new potential. The first projector product now needs space for
s + b columns for s seeds and b bands. With G plane waves, enrichment
costs O(Gb(s + b)) and saves repeated Davidson sweeps with O(Gm²)
projection and O(m³) diagonalization for subspace dimension m. Small
spheres without room for the entire expansion keep the independent start.

A projected norm ≤ 1e−12 leaves a zero column. To avoid a device-to-host
rank check, assign its decoupled diagonal entry 2B + 1 Ha on each sweep,
where B is the maximum column sum of |Re| + |Im| in S†HS in Ha. This
bounds the seed spectrum in magnitude. By the variational principle
at least b physical eigenvalues lie below the replacement diagonal.
The CUDA test checks both a positive spectrum with a redundant guess
and a shifted cosine Hamiltonian in one warm sweep. Disabling enrichment
missed the shifted root by 0.284079 Ha.

With the built-in loop, the first trial threshold is 1e−4 Ha. While
the previous unmixed density residual d exceeds the density tolerance τ,
use min(1e−4, d) in Ha. At d ≤ τ or on the last allowed iteration,
switch permanently to min(1e−6, τ/10) Ha. Custom stages or criteria
use that final target throughout. Only a full-accuracy iteration can
satisfy the density check. Occupations, entropy and the independent
final-band derivative calculation are unchanged.

The first candidate overran the projector workspace in the Γ regression.
After sizing the workspace for the enriched block, Tack A100 job
`c-9a1f2d8a-b40` in `pw-nc-upf-v1-both-opt4-11c8c9f9a-retry` succeeded.
All 24 scoped CTests and both parser tests passed. Two invocations of
`check.py --repeats 2` passed all 32 cases per pairing and all 16
coupling differences per backend. All four sets of live QE 7.6 pins
matched the archive excluding raw output hashes. Maximum absolute errors
include −TS, every force component and all six stress components.

| Comparison | Free energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| --- | --- | --- | --- |
| CPU vs QE | 1.415e−6 | 3.177e−6 | 9.928e−7 |
| CUDA vs QE | 1.415e−6 | 3.030e−6 | 9.928e−7 |
| CUDA vs CPU | 4.078e−11 | 1.477e−7 | 7.735e−8 |

Coupled v1 wall seconds in the same job, one MPI rank,
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. Each entry gives the
first fresh process followed by three warm samples. The baseline used
the same CUDA probe directly. Totals pair both meshes within a repeat.

| Mesh | CUDA before | CUDA after | CPU | QE |
| --- | --- | --- | --- | --- |
| Γ | 1.641, 1.464, 1.430, 1.440 | 1.165, 1.159, 1.164, 1.182 | 2.608, 2.596, 2.614, 2.610 | 3.966, 3.963, 4.025, 3.972 |
| 2×2×2 | 4.834, 4.805, 4.813, 4.788 | 2.994, 2.945, 2.971, 2.966 | 6.881, 6.897, 6.917, 6.871 | 7.688, 7.895, 7.738, 7.661 |
| Total | 6.475, 6.270, 6.244, 6.229 | 4.158, 4.104, 4.135, 4.147 | 9.489, 9.493, 9.531, 9.481 | 11.655, 11.858, 11.763, 11.633 |

Best warm total CUDA was 1.52x faster than baseline, 2.31x faster than
CPU and 2.83x faster than QE. CUDA was 2.24x faster than CPU at Γ and
2.33x faster than CPU on the mesh. CPU was 1.23x faster than QE overall
and 1.12x faster than QE on the mesh alone.

## Real inner products for time-reversal invariant spheres

QE 7.6 (`9f93ddec4`) uses DGEMM in
`KS_Solvers/Davidson/regterg.f90` (`regterg`) and
`PW/src/add_vuspsi.f90` (`add_vuspsi_gamma`). Its Γ half-sphere
contraction doubles the sum and subtracts the extra origin term.
Here the CPU solver retains the full sphere at Γ and at mesh points
where the existing symmetry checks admit the map P(G) = −G−2k.

For x and y satisfying x(P(G)) = conj(x(G)) and likewise for y,
imaginary contributions to x†y cancel between partners. A fixed point
contributes one real product. With R(x) the interleaved real and
imaginary parts already stored in memory,

    x†y = R(x)ᵀ R(y)
    R(B D B† Ψ) = R(B) D [R(B)ᵀ R(Ψ)]
    V† H ΔV = R(V)ᵀ R(H ΔV).

Thus each new projected block and both passes of correction projection
use real BLAS, as do the two projector products. For G modes, p projector
columns, s basis vectors and b new columns, the contraction cost remains
O(G b (s + p)). Each inner product uses 2G real multiply-adds and the
projected matrix stores one double per entry. The complex path remains
available for unpaired modes, seeds or projectors. The test starts with
just the origin and checks that an imaginary projector pair generates
the exact missing direction in one expansion. The SCF thresholds, final
orbital check and derivatives are unchanged.

### Attempt 3 measurements

Tack A100 job `c-87da7927-a36` in `pw-nc-upf-v1-both-a3-abe883`
succeeded. The incremental refresh preserved older source timestamps
and Ninja reused the baseline objects. Only baseline results from this
job are used. The two direct coupled CPU runs on `abe883dd2` took
2.640 and 2.619 s at Γ and 6.869 and 6.932 s on the mesh.

Clean job `c-ce5538a7-3ef` in `pw-nc-upf-v1-both-a3-abe883-clean`
succeeded. Both directories are under
`/mdata/lijichen/molcrafts/.tack-autodev-runs/`. Suppressing the real
KB contribution in a disposable build made the new unit test miss the
ground energy by 0.5 Ha. After restoring and recompiling Davidson, all
106 scoped CTests passed. Both QE parser tests passed. Live QE 7.6 pins
are in `qe/0/pins.json` and `matched/{0,1,2,3}/pins.json` under
`.molq/jobs/8f44a983dfef45fc8ec6849a2d367af0/` in the clean directory.
The archived fixtures and pins are unchanged.

Maximum absolute errors over four repeats of eight cases, including
−TS, all six Cartesian force entries and six Voigt stress entries.
The last two rows compare coupled minus diagonal differences to QE.
QE gave identical observables for both encodings.

| Comparison | Free energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| --- | --- | --- | --- |
| CPU vs QE | 1.415e−6 | 3.177e−6 | 9.928e−7 |
| CUDA vs QE | 1.415e−6 | 3.030e−6 | 9.928e−7 |
| CUDA vs CPU | 4.080e−11 | 1.477e−7 | 7.735e−8 |
| CPU difference | 3.147e−8 | 4.728e−6 | 6.859e−7 |
| CUDA difference | 3.146e−8 | 4.728e−6 | 6.859e−7 |

Full process seconds for positional input with one MPI rank,
OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. First sample then three
warm repeats. Totals pair meshes within each repeat.

| Input | QE | CPU | CUDA |
| --- | --- | --- | --- |
| Γ coupled | 3.859, 3.880, 3.896, 3.780 | 2.552, 2.554, 2.556, 2.549 | 1.442, 1.294, 1.274, 1.210 |
| 2×2×2 coupled | 7.539, 7.600, 7.654, 8.016 | 6.403, 6.412, 6.405, 6.357 | 3.070, 3.072, 3.054, 3.364 |
| Coupled total | 11.398, 11.479, 11.550, 11.796 | 8.955, 8.966, 8.961, 8.907 | 4.513, 4.366, 4.329, 4.574 |
| Γ diagonal | 4.134, 4.155, 4.071, 4.050 | 2.847, 2.674, 2.681, 2.679 | 1.221, 1.281, 1.233, 1.268 |
| 2×2×2 diagonal | 6.644, 6.617, 6.763, 8.776 | 6.958, 6.920, 6.953, 6.965 | 2.975, 3.070, 3.119, 3.014 |

Comparing best warm coupled totals, CPU was 1.29x faster than QE.
CUDA was 2.65x faster than QE and 2.06x faster than CPU. Within individual
repeats CUDA was 1.98x, 2.05x, 2.07x and 1.95x faster than CPU.
The mesh alone still missed the CPU target on best warm times
(6.3575 s versus the 6.3331 s needed). On the diagonal mesh CPU was
1.05x slower than QE. These timings include parsing, SCF and derivatives.

### CUDA projector reuse across k-point switches

For the operator applied by QE 7.6 `PW/src/add_vuspsi.f90`
(`add_vuspsi_k`), each rotated projector block B̃ₖ depends on geometry
and k alone. The CUDA solver builds it in column-major order with G
contiguous and starts sphere k at complex element Σⱼ<ₖ GⱼPⱼ. Each
Davidson block still computes C = B̃ₖ†Ψ and HₙₗΨ = B̃ₖΛC. Since the
rotation diagonalizes the full same-l coupling, this preserves the
off-diagonal entries of the positional UPF. The force and strain path
continues to contract the original D.

With S sweeps of the mesh, constructing the columns once reduces the
number of phase and harmonic evaluations from O(S Σₖ GₖPₖ) to
O(Σₖ GₖPₖ). Selecting a cached sphere costs one pointer change for β.
The packed blocks occupy 16 Σₖ GₖPₖ bytes. If this exceeds the original
single-sphere allocation by more than 64 MiB, each bind regenerates
its block in the shared workspace. Both paths use the solver stream.
The cache changes neither Davidson stopping decisions nor SCF transfers.

`DeviceBandSolver.BindKpointRestoresCoupledUpfAcrossUnequalSpheres`
visits the shifted sphere, Γ and the shifted sphere again. It checks
every complex coefficient of three bands against an independent CPU
contraction of the original full D with two Si atoms.

Tack A100 job `c-f04754e3-29b` succeeded in
`/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-nc-upf-v1-cuda-port-a3-cache`.
Under `.molq/jobs/dfd30d6802fc4a3ca2fdbd5568c7e4dd/`, `mutation.log`
shows a coefficient error of 0.1116 when both spheres use offset zero.
After restoring the correct offset, all 24 scoped CUDA tests passed.
Both runs of all eight decks passed the CPU, CUDA and live QE 7.6
comparisons, including the coupling controls. See `results.json` for
component errors and `matched/{0,1}/pins.json` for live pins.

Coupled positional UPF full-process seconds, one MPI rank,
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.

| Input | QE | CPU | CUDA |
| --- | --- | --- | --- |
| Γ | 3.963, 3.928 | 2.534, 2.555 | 1.344, 1.177 |
| 2×2×2 | 7.752, 7.683 | 6.447, 6.404 | 3.006, 2.988 |
| Total | 11.715, 11.611 | 8.981, 8.959 | 4.349, 4.166 |

On these totals CPU was 1.30x faster than QE in both repeats.
CUDA was 2.69x and 2.79x faster than QE and 2.06x and 2.15x faster
than CPU. The first Γ run alone was 1.89x faster than CPU. These
measurements compare backends and do not isolate the cache speedup.

### Small-argument radial quadrature

In Tack A100 job `c-bdc6c356-5c0`, the unchanged CPU profile sampled
`regularized_bessel_jet` 35 times at Γ and 99 times on the mesh, including
specialized copies. FFTW was the largest cost. For the radial transforms
above (QE 7.6 `upflib/vloc_mod.f90`, `init_tab_vloc`, and
`upflib/init_us_1.f90`, `init_us_1`), write Kₗ(x) = jₗ(x)/xˡ for x = qr.
On [0,1] evaluate Kₗ and −Kₗ₊₁ = K′ₗ/x by Horner's rule in x² with

    c(l,0) = 1/(2l+1)!!
    c(l,n) = -c(l,n-1)/(2n(2l+2n+1)),  n = 1,…,9.

The alternating remainder is bounded by 1/21! for all four orders.
This includes the analytic limit at zero. The two polynomials take
18 multiply-add steps per sample using 40 compile-time coefficients,
eliminating runtime divisions and convergence checks on this interval.
The quadrature weights, large-argument recurrence and stress convention
are unchanged.

Run `pw-nc-upf-v1-both-opt2-bessel-18cc0cde1` used one MPI rank and
one thread each for OpenMP and OpenBLAS. All 27 scoped tests, eight
radial tests (one overlaps), two parser tests and four runs of eight
live QE decks passed. Maximum absolute errors against QE across both
backends were 1.415e-6 Ha, 3.177e-6 Ha/Bohr and 9.928e-7 eV/Å³.

Coupled positional UPF process seconds, first run then three warm runs.

| Input | CPU before | CPU after | CUDA after | QE |
| --- | --- | --- | --- | --- |
| Γ | 2.544, 2.529, 2.534, 2.540 | 2.546, 2.527, 2.510, 2.531 | 1.329, 1.183, 1.191, 1.159 | 3.943, 3.911, 3.901, 3.899 |
| 2×2×2 | 6.387, 6.607, 6.376, 6.420 | 6.349, 6.307, 6.365, 6.398 | 4.687, 2.969, 3.022, 5.309 | 7.752, 7.673, 7.700, 7.682 |

Best warm paired CPU totals went from 8.911 to 8.833 s, within the
observed timing spread. CPU was 1.31x faster than QE and CUDA was
2.13x faster than CPU on best warm totals. CUDA missed the CPU speed
target on the cold and last warm runs. The diagonal mesh control also
remained below the CPU target (6.910 s versus QE's 6.815 s best warm).
