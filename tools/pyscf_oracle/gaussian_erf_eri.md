# Gaussian erf ERI quartet oracle

`pin_gaussian_erf_eri.py` uses PySCF 2.15.1 `Mole.intor_by_shell` directly,
with explicit Bohr geometries and def2-TZVPPD orbital/ECP maps imported from
`pin_def2_tzvppd.py`. It does not allocate a molecular rank-four tensor.
The checked-in header and JSON are generated together:

```sh
PYTHONDONTWRITEBYTECODE=1 /root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_erf_eri.py --basis def2-tzvppd --molecules H2O CH3I --omega 0 0.3 --representations cart sph --output tests/cpu/scf/data/gaussian_erf_eri_pins.h
```

The JSON records the exact quartet indices, geometry, raw basis/ECP maps,
libcint shell descriptors and environment (including radial coefficients),
normalization, ordering, command, versions and SHA256 hashes of the generator,
its geometry source, installed PySCF entry points, libcint header and binary,
and four upstream libcint 6.2.0 source files. The installed header reports
6.2.0. The wheel does not establish exact binary/source identity; upstream
source hashes identify the algorithm reviewed, not a reproducible wheel build.

The manifest includes all 35 unordered angular multisets through f, the most
contracted and most diffuse shells for each l, all eight spdf permutations,
and explicit off-center quartets on every atom with available angular momentum.
CH3I includes contracted iodine d shells and C/I ffff blocks at nonzero Boys x;
ffff requires seven roots. Every component is pinned for both operators and
both representations. Omega zero follows libcint's full-Coulomb convention.

The tests call the CPU Rys block method with the pinned shell coefficients in
libcint Cartesian normalization. Cartesian blocks are compared directly;
spherical blocks are transformed one index at a time using native `CartToSph`
matrices and compared independently against `int2e_sph`. This isolates the
integral kernel and transform from SCF, ECP integrals and basis-table setup.
The latter has separate `Def2TZVPPD` setup/overlap units. Acceptance is maximum
absolute error <= 1e-8 Hartree per molecule/operator/representation, with no
relative-error exemption for small components. Tests never execute PySCF.

Reviewed upstream algorithm: `g2e.c:CINTg0_2e` scales the Boys argument by
`theta=omega^2/(omega^2+rho)`, scales the prefactor by `sqrt(theta)` and maps
`u` to `theta*u/(1+(1-theta)*u)` before the two-dimensional recurrence and HRR.
`cint2e.c:CINT2e_loop_nopt` contracts primitive products;
`cart2sph.c:c2s_sph_2e1` transforms each index, and `rys_roots.c:CINTrys_roots`
selects root routines up to the seven-root case. Existing CPU kernels already
implement this structure. Numerical qualification below determines whether a
kernel repair is needed. Nonfinite omega rejection is tested separately: the
value method now matches the derivative method instead of silently selecting
full Coulomb for NaN or generating NaNs for infinity.

## CPU result (2026-11-19)

Release x86 build of `atomiverse` and `atv_tests` succeeded with HF enabled,
CUDA/PW/GPW disabled and OpenBLAS. Only these three new cases ran:

```sh
ctest --test-dir /root/data/dft-loop/build/gaussian-erf-eri-cpu -R '^GaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega)$' --output-on-failure -V
```

All three passed. Each representation covers 64 H2O and 75 CH3I quartets
at each omega: 556 complete pinned blocks in total. One OpenMP/OpenBLAS
thread; Cartesian and spherical test bodies took 17 and 13 ms respectively.
Maximum absolute component errors in Hartree:

| Molecule | Omega (Bohr^-1) | Cartesian | Spherical |
| --- | --- | --- | --- |
| H2O | 0 | 5.3290705182007514e-15 | 1.5543122344752192e-15 |
| H2O | 0.3 | 8.8817841970012523e-16 | 3.8857805861880479e-16 |
| CH3I | 0 | 3.5527136788005009e-15 | 2.6645352591003757e-15 |
| CH3I | 0.3 | 1.1726730697603216e-15 | 3.8857805861880479e-16 |

No recurrence, root or transform repair was necessary for this panel. These
are CPU integral-method units, not SCF energy/gradient/multipole or SPICE
acceptance. CUDA remains a separate deferred item. The build tree was removed
after validation; configure/build/test logs remain in `/tmp/gaussian-erf-*.log`.

## CPU revalidation on the CUDA item branch (2026-11-19)

Reused `dft/gaussian-erf-eri-cuda` and merged `loop/dft` without rewriting
history. The prescribed generator reproduced the header byte-for-byte; its
JSON now records this worktree's generator paths. The tests additionally
require exactly 64 H2O and 75 CH3I quartets per operator and representation.
No kernel change was required.

Configured `/root/data/dft-loop/build/gaussian-erf-eri-cuda` with Release,
HF/tests ON, CUDA/PW/GPW OFF and OpenBLAS, then successfully built only
`atomiverse atv_tests` with `cmake --build` (`-j 32`). With
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, the anchored three-case
`GaussianErfERI` filter above passed 3/3 (Cartesian 0.07 s, spherical 0.04 s,
invalid omega 0.02 s). Configure/build logs are
`/tmp/gaussian-erf-eri-cuda-{configure,build}.log`. The build tree was removed.
This completes CPU block revalidation only; CUDA was not built or run, and
full SCF quantities and SPICE acceptance are outside this step.

### Revalidation after the current integration merge

Merged the current `loop/dft` without conflicts, retaining both branches'
behaviour. The prescribed pin generator reproduced both files unchanged;
no CPU code changes were needed. The prescribed Release/OpenBLAS configuration
and `cmake --build /root/data/dft-loop/build/gaussian-erf-eri-cuda --target atomiverse atv_tests -j 32`
succeeded. The anchored three-case filter passed 3/3, checking all 556 blocks
for finite components and maximum absolute error <=1e-8 Ha. Cartesian and
spherical bodies took 9 ms and 11 ms. Logs are in
`/tmp/gaussian-erf-eri-cuda-{configure,build,test}.log`.
The newly created build tree was removed. CUDA implementation/build/run and
full molecular DFT acceptance remain pending; this is CPU reference validation.


## CUDA implementation and validation plan

The private `cuda::scf::internal::GaussianErfERI` engine mirrors the reviewed
CPU Rys implementation; it adds no public solver class or Frame entry point.
The eventual RKS/UKS method owns this engine alongside its other integral state.
It supports Cartesian orbital shells s through f, ragged primitive contractions,
and bare Coulomb (`omega=0`) or long-range erf (`omega>0`, Bohr^-1).
Unsupported angular momentum throws naming the missing CUDA kernel; negative
or nonfinite omega throws before enqueueing work. No host integral fallback
is present.

Setup uploads shell descriptors, primitive tables and immutable `CartToSph`
coefficients. It reserves a 16,464-double recurrence slab and two 10,000-double
blocks (291,712 bytes total scratch). One thread evaluates a complete contracted
quartet with FP64 roots 1–7, canonical pair swaps, attenuation root mapping,
VRR and HRR; component indices map back to the requested shell order. The
closed-form root fits and Jacobi/Wheeler–Schmidt branches are device transplants
of the CPU sources, not a separate quadrature formula. Root-finder failure
poisons the output with NaNs instead of returning zero integrals. Four
stream-ordered kernels transform individual indices on device for spherical
output. Evaluation performs no allocation, device-to-host copy or synchronization.
The engine is stream-bound and noncopyable; callers consume its borrowed output
before the next evaluation. Setup and destruction remain outside run loops.
This initial quartet implementation makes no throughput claim.

`CudaGaussianErfERI.Def2TZVPPDCartesian`, `.Def2TZVPPDSpherical` and
`.RejectsInvalidOmega` consume the same checked-in header as the CPU units.
Each representation checks all 64 H2O and 75 CH3I quartets at both omega values
(556 blocks total across both representations), every component finite and
maximum absolute error <=1e-8 Ha. A non-default stream and repeated engine reuse
exercise ordering and scratch reset. Only setup and explicit test retrieval
synchronize. Tests never call PySCF or read outside the repository.

The required native batch is:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega)$'
```

The first A100 batch (`20261119-062221-d0dd33`) failed compilation: the
transplanted inline `poly_value1` helper lacked a device qualifier. The helper
reported `status=failed`, no tests run and `cancel=ok`. The qualifier is fixed;
CUDA numerical acceptance was still pending. The second batch
(`20261119-063026-121bd2`) also failed compilation, with `cancel=ok` and no
tests run: formatting reordered the two root includes. The dispatcher now
includes its iterative dependency directly, with self-contained constants and
standard includes. The third batch (`20261119-063755-83e3d9`) built
`atomiverse` and `atv_tests_cuda` and passed all three tests on NVIDIA A100
80GB PCIe (sm_80, driver 590.48.01): Cartesian 6.26 s, spherical 6.22 s and
invalid omega 0.39 s. Its final JSON says `status=passed`, `exit_code=0`,
`100% tests passed, 0 tests failed out of 3` and `cancel=ok`. All 556 pinned
blocks satisfy the unchanged finite-component / <=1e-8 Ha gate. Three helper
calls were made; both initial compile failures remain recorded above. Logs
and final JSON are retained under `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/`
and `/root/data/dft-loop/gaussian-erf-eri-cuda-run3.json`. No local build tree
was created; the helper released each remote machine.
Integral acceptance does not qualify complete KS energies, gradients, dipoles,
quadrupoles or SPICE comparisons. Numerical pin generation is offline, but
regeneration hashes four fetched upstream files and therefore needs proxy access.

The upstream v6.2.0 checkout supplies an Apache-2.0 LICENSE (reproduced beside
the device sources); the CUDA mirror corrects the older CPU comments' BSD label.
Reviewed source hashes:

| libcint v6.2.0 file | SHA256 |
| --- | --- |
| `g2e.c` | `631289b1a9ff1198e585f8ba610e97445e8bdfa3effe14d2578418f42a482a12` |
| `rys_roots.c` | `493a38a47d7230a85ae7f52aa10ef02831f967704933dcd3fa445ca14ba4c14f` |
| `rys_wheeler.c` | `cc14a486494925d751ea7fa5edbc3588103937486278e9ddb86ab446dfd4f277` |
| `fmt.c` | `c54a8235b3096b8180fcc3802093852ea421087897a44352f343a5d0dc295d84` |
| `find_roots.c` | `ffa16838521c25356c4362b9dda0b17b09ec07be685647a5622eca9583f48d96` |
| `roots_for_x0.dat` | `5f014589d4350666ab08a428fcc45fa49cfa0eadf7143abec43704f4d15134dc` |

## CUDA CPU-twin requalification (2026-11-19)

After merging current `loop/dft`, both representation units additionally
compute each CPU Rys block and independently transform its spherical indices.
All 556 device blocks must have finite components and maximum absolute error
<=1e-8 Ha against both the offline pins and CPU blocks. The device evaluator
does not reuse `launch_eri_lgt1`; its scratch is preallocated by its owner, so
the allocation/synchronization defect in that separate launcher is not on this
path. No public method API changed.

One helper call in this follow-up used the exact native batch command above.
Run `20261119-071134-58ca9b` built both requested targets and returned
`status=passed`, `exit_code=0`, `cancel=ok`, and 3/3 tests passed on NVIDIA
A100 80GB PCIe (driver 590.48.01; configured CUDA architecture 80).
Cartesian, spherical and invalid-omega times were 6.32, 6.27 and 0.38 seconds.
Raw logs are under `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-071134-58ca9b/`.
No local build tree was created. This evidence qualifies only the integral
units, not complete SCF or SPICE acceptance.

## Device screening follow-up (2026-11-19)

Merged the current `loop/dft` into the item branch. The suite is now named
`GaussianErfERICUDA`. Omega-zero device results are compared directly with
CPU `rys_eri_block` (full Coulomb), as well as the offline pins.

Optional screening computes both Coulomb pair self-quartets on device and
reduces their diagonal maxima to Schwarz bounds. The target kernel initializes
every output component before its device-only screening branch. For spherical
blocks the bound includes the product of maximum transform-column L1 norms,
so the threshold bounds error in the returned representation. Nonfinite bounds
do not screen. Threshold zero bypasses bound calculation. Workspace adds only
two doubles; setup preallocates everything, with no hot-loop allocation or
synchronization. Pair bounds are recomputed for each screened call; this initial
implementation makes no speedup claim.

The `Screening` unit checks 32 first/last representatives spanning maximum
angular momentum s–f, both operators and both representations against
unscreened output at 1e-8 Ha,
forces screening after populated output, verifies exact zero initialization,
and reruns unscreened evaluation to check scratch reuse. It also rejects
negative/nonfinite thresholds. Existing representation units retain finite and
<=1e-8 Ha gates against both CPU and offline pins.

The first follow-up batch (`20261119-073746-b1c343`) built both targets and
passed all 556 pin/CPU comparisons plus invalid omega rejection, but the
screening unit exceeded its 10-second unit timeout. JSON reported failed,
exit_code=8 and cancel=ok. Screening was scoped to the 32 representatives
above; the full 556-block numerical panel and all error assertions remain.

The second follow-up batch (`20261119-074625-bdbbb7`) built `atomiverse` and
`atv_tests_cuda` on NVIDIA A100 80GB PCIe (sm_80, driver 590.48.01). Its final
JSON reports `status=passed`, `exit_code=0`, `cancel=ok` and 4/4 tests passed.
Cartesian, spherical, invalid omega and screening took 6.25, 6.23, 0.38 and
2.28 seconds respectively. Two runner calls were made in this follow-up.
Exact final command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^(GaussianErfERICUDA\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega|Screening))$'
```

Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-screening-run2.json`;
raw logs: `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-074625-bdbbb7/`.
No local build tree was created. This qualifies integral units only; SCF
energies, gradients, multipoles and SPICE acceptance are outside this item.


## Current integration revalidation (2026-11-19)

Merged `loop/dft` into the existing item branch without conflicts. Restored
suite name `CudaGaussianErfERI` to match the required acceptance command and
added an explicit 278-block count per representation (556 total). The existing
device recurrence, roots, ragged contractions, four-axis transforms and
screening implementation required no changes.

One helper call built `atomiverse atv_tests_cuda` and passed all four scoped
units on NVIDIA A100 80GB PCIe (sm_80, driver 590.48.01), batch
`20261119-081252-0447f3`. The final JSON reports `status=passed`, `exit_code=0`,
`cancel=ok`, and `100% tests passed, 0 tests failed out of 4` (15.54 seconds
total). Both representation units compare every finite component to the offline
pins and current CPU within 1e-8 Ha; invalid omega and screening units pass.

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega|Screening)$'
```

Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-current.json`.
Raw build/test logs are in the batch directory under
`/root/data/dft-loop/runs/gaussian-erf-eri-cuda/`. No local build tree was
created. This integral acceptance does not qualify full RKS/UKS methods,
analytic nuclear gradients, multipoles or SPICE observables.

## Bounded CUDA batch output and matched timing (2026-11-19)

Merged current `loop/dft` (77ff2c650) into the existing item branch without
conflicts. Added private `evaluate_batch`: up to 16 quartets with one operator,
representation and screening threshold, returning fixed-stride device blocks.
Setup preallocates 1,280,000 output bytes in addition to the recurrence/screening
workspace. The whole request is validated before enqueueing. Quartets reuse the
single recurrence workspace in stream order and copy their valid components to
separate output slots on device. There is no molecular n^4 tensor, hot allocation,
host numerical fallback, D2H transfer or synchronization in batch evaluation.
This is bounded batched output, not parallel quartet execution. All four
spherical indices continue to transform on device. Public method APIs are
unchanged; complete CUDA RKS/UKS remains separate work.

Renamed the scoped suite to `GaussianErfERICuda`. Its two representation units
now process all 556 distinct blocks through batches, including partial final
batches on a non-default stream; each finite component must match both CPU and
pins within 1e-8 Ha. Omega zero uses CPU full Coulomb. Batch size/null/index
rejection supplements invalid omega tests. Screening retains its existing
32-representative controls. No oracle runs during tests.

Two wrapper invocations were made in this step. The first was rejected by
argparse (`--cmake-flags` needed `=` before its leading-dash value), before any
job submission; it produced no JSON. The second built both requested targets,
passed all four scoped units, built the standalone benchmark, and completed it.
Final JSON reports `status=passed`, `exit_code=0`, `cancel=ok`, 4/4 tests passed,
and NVIDIA A100 80GB PCIe (driver 590.48.01); the benchmark confirms SM 80.
Batch: `20261119-083824-48ce6d`. Test times: Cartesian 5.91 s, spherical 5.89 s,
invalid omega/batch 0.37 s, screening 2.28 s (14.78 s total).

Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^(GaussianErfERICuda\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega|Screening))$' --cmake-flags=-DATV_BUILD_BENCHMARKS=ON --run 'cmake --build /work/build --target bench_gaussian_erf_eri -j 16 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /work/build/bin/bench_gaussian_erf_eri'
```

The benchmark matches all 556 pinned quartets, coefficients, both operators and
representations, with screening disabled on both backends. One CPU thread, one
full-workload warmup and two repetitions. Means per full workload:

| Measurement | Time (ms) |
| --- | ---: |
| CPU wall, including allocation/transforms/pin checks | 24.9639 |
| CUDA events, integral/transform kernels plus device batch copies | 10852.8 |
| CUDA transfer-inclusive wall through pinned retrieval | 10855.5 |

Maximum device/pin component error: 5.32907e-15 Ha. Event intervals can include
host enqueue gaps. Setup is excluded. The serial one-thread-per-quartet engine
is substantially slower on this small panel; no speedup is claimed. Full timing
boundaries are documented in `benchmarks/perf/scf/gaussian-erf-eri.md`.
Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-batched-run2.json`.
Raw logs: `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-083824-48ce6d/`.
No local build tree was created. These passes qualify the integral slice only,
not full SCF energies, analytic nuclear gradients, multipoles or SPICE data.


## Required CUDA suite revalidation (2026-11-19)

Reused the item worktree and merged current `loop/dft` (e67606375) cleanly.
The existing private device Rys implementation needed no numerical changes.
Aligned all four unit names to `GaussianErfERICUDA` for the required filter.
Both representations retain exactly 278 blocks (556 total), finite-component
checks and independent <=1e-8 Ha comparisons against pins and CPU; omega zero
uses CPU full Coulomb. Device screening and invalid omega controls remain.

One helper call built `atomiverse atv_tests_cuda` and passed all four units
on NVIDIA A100 80GB PCIe (sm_80, driver 590.48.01), batch
`20261119-091506-ed0b7e`. Final JSON reports `status=passed`, `exit_code=0`,
`cancel=ok`, and `100% tests passed, 0 tests failed out of 4`.
Cartesian, spherical, invalid omega and screening took 5.99, 5.89, 0.39 and
2.28 seconds respectively. Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^GaussianErfERICUDA\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidOmega|Screening)$'
```

Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-required.json`.
Raw logs are in the batch directory under
`/root/data/dft-loop/runs/gaussian-erf-eri-cuda/`. No local build tree was
created. This qualifies the integral slice only; full KS energies, gradients,
multipoles and SPICE acceptance remain separate.


## Setup-owned legacy scratch and requested suite (2026-11-19)

Merged current `loop/dft` (cd933ffd6) into the existing item branch. Retained
its reviewed private CUDA Rys implementation through seven roots, device
contraction and four spherical transforms, setup workspace, and all 556
CPU/offline-pin comparisons at the unchanged finite / 1e-8 Ha gates.

Repaired `launch_eri_lgt1`: its f-shell workspace is now explicitly supplied
by the owning `RHFFockDevice`, allocated in `build` and released in `destroy`.
The launcher no longer allocates, synchronizes or frees. A missing f-shell
workspace throws before launching. The private erf engine remains independent
of this legacy dense Coulomb launcher; this repair does not qualify a complete
SCF loop or its residency.

Aligned the four scoped units to `CudaGaussianErfERI` and renamed rejection
to `RejectsInvalidInput`. Added rejection checks for empty shells, zero
primitive counts, null primitive arrays, incorrect Cartesian dimensions,
nonfinite centers, nonpositive/nonfinite exponents and nonfinite coefficients,
plus the legacy launcher's workspace requirement. Existing omega, shell-index,
batch and screening controls remain. Tests never invoke PySCF or the network.

One helper invocation built `atomiverse atv_tests_cuda` and passed all four
requested units on NVIDIA A100 80GB PCIe, sm_80 (driver 590.48.01), batch
`20261119-094054-567e0b`. Final JSON reports `status=passed`, `exit_code=0`,
`cancel=ok`, and 100% tests passed (4/4). Cartesian/spherical/rejection/screening
unit times were 5.90/5.94/0.37/2.24 seconds (14.75 seconds total).
Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-current.json`;
raw logs: `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-094054-567e0b/`.

Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidInput|Screening)$'
```

Timing: blocked (no timing command submitted in this step). Full KS energy,
gradient, multipoles and SPICE acceptance are outside this integral unit slice.
No local build tree was created.


## Cold and best-of-three timing gate (2026-11-19)

Reused the item branch and merged `loop/dft` ec76a9b7f. The existing private
engine and four scoped units required no numerical change. Fixed the timing
harness's two-trial mean to record the first integral workload after setup
and three subsequent warm trials, reporting each trial and the minimum wall
time independently for CPU and CUDA. Both wall intervals include pin checks;
CUDA additionally includes request preparation, padded pinned retrieval and
stream completion. Persistent setup/allocation is excluded. No engine hot-path
synchronization or host integral fill was introduced.

One helper call, batch `20261119-100616-afbbe5`, built both requested targets,
passed 4/4 scoped units and built/ran the standalone timing harness. Final JSON
reports `status=passed`, `exit_code=0`, `cancel=ok`, NVIDIA A100 80GB PCIe,
sm_80, driver 590.48.01. All 556 blocks pass finite/1e-8 Ha checks against both
CPU and pins. Rejection and screening/reuse tests pass. The benchmark's maximum
device/pin error is 5.32907e-15 Ha. Cold CPU/CUDA wall is 24.5333/10875.4 ms;
warm CPU/CUDA wall trials are 25.26/10857.5, 25.0214/10857.4 and
25.0554/10856.7 ms. Best-of-three is 25.0214/10856.7 ms. CUDA is substantially
slower; no performance advantage is claimed. Complete SCF, forces, moments and
SPICE acceptance are outside this integral slice.

Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidInput|Screening)$' --cmake-flags=-DATV_BUILD_BENCHMARKS=ON --run 'cmake --build /work/build --target bench_gaussian_erf_eri -j 16 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /work/build/bin/bench_gaussian_erf_eri'
```

Final JSON: `/root/data/dft-loop/gaussian-erf-eri-cuda-cold-best3.json`.
Raw outputs: `/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-100616-afbbe5/`.
No local build tree was created.

## CUDA simplification recheck (2026-11-19)

Simplified only this item's diff against `loop/dft`: canonical shell pairs
make the alternate recurrence-layout branches unreachable, so removed those
branches and their stored flags/temporary dimensions. Removed redundant
parameter aliases and unused includes; reused the output-stride and root-count
constants. Numerical recurrences, public/backend shape, screening and pins
are unchanged.

Exactly one Lavas helper invocation built `atomiverse atv_tests_cuda` and
passed the same four CUDA units on NVIDIA A100 80GB PCIe (sm_80): Cartesian,
spherical, invalid input and screening. Total test time was 14.73 seconds;
JSON reports `status=passed`, `exit_code=0`, `cancel=ok`.

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-erf-eri-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidInput|Screening)$'
```

Evidence: `/root/data/dft-loop/gaussian-erf-eri-cuda-simplify.json` and
`/root/data/dft-loop/runs/gaussian-erf-eri-cuda/20261119-103015-9ca346/`.
No CPU checks or benchmark were run, as requested for this device-only cleanup.
No local build tree was created. Full molecular/SPICE acceptance remains
outside this integral slice.
