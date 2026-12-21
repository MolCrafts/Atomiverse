# Gaussian spin J/K reference panel

Generate offline with:

```sh
/root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_jk_erf.py --basis def2-tzvppd --molecules H2O H2O+ --omega 0.3 --include-zero-beta --output tests/cpu/scf/pins/gaussian_jk_erf.h
```

The generator calls PySCF `scf/hf.py:get_jk`, which delegates to
`scf/_vhf.py:direct` and `lib/vhf/nr_direct.c:CVHFnr_direct_drv` /
`CVHFdot_nrs8`. It never constructs a molecular ERI tensor or runs SCF.
The existing CPU ExactJK implementation already supplies independent-density
J/K requests, distinct eightfold AO permutations with coincident-index
multiplicities, range-separated exchange, and zero-budget shell streaming.
No production CPU contraction change is needed for this panel.

The adjacent pin JSON records explicit Bohr geometry, native real-spherical
AO labels and shell offsets, basis data, reproducible fixed density recipe,
source/binary hashes and output hash. All seven full matrices per case are
stored in the header, including both input spin densities. J uses their sum;
full and erf(0.3 r)/r exchange use each spin separately. Omega zero means
bare Coulomb. The appended H2O-restricted control copies the alpha density to beta, retaining
the original four-case ordering. Its full and erf exchange matrices are equal
across spins, and J contracts twice the alpha density.
The zero-beta controls retain the alpha density and zero every
beta AO entry; they are contraction controls, not physical H2O determinants.

`GaussianJKSpinPins` consumes only checked-in data. Cached and zero-budget
paths compare finite output entries with maximum absolute error <=1e-8 Ha.
The repeated density factors 1/.8/1 test incremental updates, changes to the
exchange scale, and independent spin channels. Preparing the same engines
for every case tests history reset, including nonzero-to-zero beta changes.
Invalid workspace/request controls do not run an SCF solve.

This panel certifies primitive CPU contraction only. CUDA implementation and
validation, full RKS/UKS energies, analytic forces and moments remain separate.
SPICE acceptance is pending and is not exercised by these units.

Validation on this host (2026-11-19): Release configuration with HF enabled,
CUDA/PW/GPW disabled and OpenBLAS succeeded; targets `atomiverse atv_tests`
built successfully. Command:

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 ctest --test-dir /root/data/dft-loop/build/gaussian-jk-erf-cuda --output-on-failure -R '^GaussianJKSpinPins\.(CachedFullAndErf|BoundedFullAndErf|InvalidWorkspaceAndRequests)$'
```

All three tests passed (2.55 s cached, 3.27 s bounded, .01 s invalid controls;
7.40 s CTest total). No CUDA helper call was made for this CPU stage.


Current CUDA scheduling is documented in the
[compacted angular-class redesign](../../benchmarks/perf/scf/gaussian-jk-erf.md#compacted-angular-class-redesign-2026-11-20).
It preserves these pins and private ExactJK ownership, and replaces the
historical worker budget, spherical quartet transforms and matrix partials.

Historical CUDA contraction implementation (`gaussian-jk-erf-cuda`)
------------------------------------------------------------------

The private `cuda::scf::internal::ExactJK` accepts borrowed row-major device
matrix views; no device pointers are added to a public solver entry. Setup
reserves density, delta, unscaled J/K history, validity flags and all integral
scratch. `compute` overwrites the requested outputs, `step` contracts resident
per-channel density differences, and `reset` invalidates history on the owning
stream. Up to eight independent channels share one integral pass. Scale changes
apply at publication and never mix exchange prefactors in history.

The resident Gaussian engine enumerates canonical shell quartets and removes
identical AO permutations before contracting the eightfold orbit. Cartesian
blocks pass through four spherical transforms copied from the method-owned
`IntegralView::c2s`, exactly as CPU ExactJK does. These include contracted
normalization; the standalone ERI oracle defaults to raw libcint transforms. Zero-density screening checks all six inter-index density blocks on
device, in both orientations; there is no approximate omission threshold in
this path. Root failure propagates NaNs. Unsupported angular momenta throw
naming the missing Gaussian CUDA engine; no CPU numerical fallback is used.

The workspace budget is bytes of owned device allocation (allocator overhead
and caller-owned input/output matrices excluded). Admission reserves 128
independent scratch lanes plus immutable shells/primitives/transforms, bounded
integral output storage and four n-by-n matrices per channel. The exact byte
count is returned by `minimum_workspace_bytes`. Zero selects this minimum;
a positive smaller budget throws before replacing a prepared engine. Each
additional `GaussianErfERI::worker_bytes` admits another concurrent quartet
lane, up to 4096 (raised from 256 for the 20-atom workload). Remaining
bytes are unused; budgeting changes batching only.
No allocation, synchronization, transfer or host decision on device data occurs
inside contraction, incremental update or reset. Setup and final test retrieval
are the transfer boundaries.

CUDA numerical acceptance passed on Lavas A100 sm_80 in the third of three
helper calls: `20261119-112924-764199`, job `job-45nsbrsn`, final JSON
`status=passed`, `exit_code=0`, `cancel=ok`, 9/9 scoped tests, 29.70 s total.
Every requested J/full-K/erf-K matrix is finite and agrees with both these
pins and CPU ExactJK within 1e-8 Ha. Each unit stays below the unchanged
10-second limit. The first submission's two timeouts and the second
submission's eight normalization failures are retained in adjacent run logs
outside the repository. The repairs replace per-quartet host launches with
resident batches and copy the owner's contracted working-AO transform rather
than using raw libcint normalization. Full SCF Frame methods, forces, moments
and SPICE acceptance are separate capabilities.

Last validation command (no runtime oracle):

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^(CudaExactJK.WaterMinimumWorkspace|CudaExactJK.WaterZeroBetaMinimumWorkspace|CudaExactJK.CationMinimumWorkspace|CudaExactJK.CationZeroBetaMinimumWorkspace|CudaExactJK.WaterBatchedWorkspace|CudaExactJK.WaterZeroBetaBatchedWorkspace|CudaExactJK.CationBatchedWorkspace|CudaExactJK.CationZeroBetaBatchedWorkspace|CudaExactJK.AdmissionAndReset)$'
```

CPU integration revalidation (2026-11-19)
----------------------------------------

Latest CPU-only revalidation merged current `loop/dft` (`f4c74635c`) without
conflicts in merge `0f0387359`. The CPU implementation and qualification
panel were already present, so no CPU production or test code was changed.
Offline regeneration with the command above reproduced the checked-in matrix
header byte-for-byte; the existing reference pins were retained. A fresh
host-recipe Release build of only `atomiverse atv_tests` succeeded with
`-j 32`. The anchored three-case CTest command above passed 3/3: cached
2.54 s, bounded 3.26 s, invalid controls 0.01 s (7.35 s total).
The build tree was removed after validation. No CUDA helper call was made;
CUDA revalidation is unrun in this CPU step. Full SCF/forces/multipoles and
SPICE acceptance remain outside this fixed-density qualification.

Reused the existing item branch and merged `loop/dft` at `427d607af`
without conflicts (merge `8f729dbe5`). The CPU implementation, generator and
three qualification units were already present; no CPU or CUDA source change
was needed. Regenerating the four-case pins with the command above reproduced
the matrix header byte-for-byte and the JSON metadata semantically (only
Python dictionary key order differed); the checked-in pins were retained.

A fresh build with the host CPU recipe (Release, HF ON, CUDA/PW/GPW OFF,
OpenBLAS, local MolPy) successfully built only the requested targets
`atomiverse atv_tests`, with 32 build jobs. The anchored three-case CTest
command above passed 3/3: cached 2.58 s, bounded 3.26 s, invalid controls
0.01 s; total 7.49 s. The build tree was removed after validation.
No CUDA helper call was made in this CPU revalidation; previous CUDA evidence
above is historical and was not rerun. Complete SCF, forces, multipoles and
SPICE acceptance are not established by this private-engine check.

CUDA complete-call follow-up (2026-11-19)
----------------------------------------

The existing resident engine needed no numerical change after CPU integration
revalidation. Review used the installed PySCF `scf/_vhf.py:direct` and
`lib/vhf/nr_direct.c:CVHFdot_nrs8` canonical shell traversal, together with
CPU `exact_jk_contraction.h` and the device's distinct eightfold contractions.
The unit panel now also subtracts populated beta history to zero without
resetting first, independently checking full and erf K, before the existing
reset/overwrite controls. All nine scoped units pass in 32.57 s; each remains
below the unchanged 10-second unit limit.

Added standalone `bench_gaussian_jk_erf`, outside CTest, validating all five
J/full-K/erf-K matrices for the populated H2O pin. Cold wall includes integral
and CUDA setup, upload, contraction, retrieval and validation; three warm
complete-overwrite calls reuse storage and include upload/retrieval. Events
measure resident operations. Full boundary definitions are in
`benchmarks/perf/scf/gaussian-jk-erf.md`. Maximum error is 6.39488e-14 Ha;
owned device workspace totals 78,303,832 bytes. Performance evidence and
capability limits are recorded in `docs/roadmap/dft.md`.

One helper call in this follow-up: run `20261119-121321-a3fafb`,
job `job-ts9vsgmw`, NVIDIA A100 80GB PCIe sm_80, final JSON `status=passed`,
`exit_code=0`, `cancel=ok`. No local build tree was made. Exact command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaExactJK\.(WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|AdmissionAndReset)$' --cmake-flags=-DATV_BUILD_BENCHMARKS=ON --run 'cmake --build /work/build --target bench_gaussian_jk_erf -j 16 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /work/build/bin/bench_gaussian_jk_erf'
```

Geometry and nonsymmetric-density follow-up (2026-11-19)
-------------------------------------------------------

The resident implementation was already committed on the item branch. Added
`CudaExactJK.ChangedGeometryNonsymmetricFull` and
`CudaExactJK.ChangedGeometryNonsymmetricErf`: def2-SVP water, two geometries,
nonsymmetric dense densities followed by a single oriented sparse AO pair,
compute followed by incremental steps, and re-prepare with populated history.
Every J and scaled K entry is finite and agrees with CPU ExactJK within
1e-8 Ha. These supplement the unchanged nine offline def2-TZVPPD pin units.
Source review included installed PySCF 2.15 `lib/vhf/nr_direct_dot.c`
`nrs8_ji_s1kl` and `nrs8_li_s1kj`, particularly identical-pair and diagonal
shell reductions, and the CPU/device distinct-permutation contractions.
No production numerical change was required.

One CUDA wrapper call built `atomiverse atv_tests_cuda` and passed all 11
scoped tests in 33.62 s (new units 0.53 and 0.54 s). Run
`20261119-125544-05187f`, job `job-jz9cwgjk`, NVIDIA A100 80GB PCIe sm_80;
final JSON `status=passed`, `exit_code=0`, `cancel=ok`. No local build tree
was created. Complete KS methods, forces, moments and SPICE remain pending.
Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaExactJK\.(WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|AdmissionAndReset|ChangedGeometryNonsymmetricFull|ChangedGeometryNonsymmetricErf)$'
```

CPU integration revalidation against loop/dft 789bd0c93 (2026-11-19)
-----------------------------------------------------------------

Reused the unmerged item worktree and merged current `loop/dft` without
conflicts in `15b5478f3`. CPU implementation, offline generator and scoped
units already existed; no CPU or CUDA production/test code was changed.
Offline regeneration reproduced the checked-in header byte-for-byte and
matched all JSON metadata except the command's temporary output path. The
existing CPU reference pins were retained for the CUDA stage.

Fresh configuration used the supplied host recipe: local MolPy, Release,
HF/tests ON, CUDA/PW/GPW OFF and OpenBLAS. Building only `atomiverse atv_tests`
with 32 jobs succeeded. The anchored three-case `GaussianJKSpinPins` command
above passed 3/3: cached 2.55 s, bounded 3.26 s, invalid controls 0.01 s;
CTest total 7.51 s, with eight OpenMP threads and one BLAS thread.
The build tree was removed after validation. No CUDA helper call was made;
CUDA revalidation is unrun in this CPU step. Previous CUDA evidence remains
historical. Public KS energies, forces, moments and SPICE acceptance remain
outside this fixed-density CPU qualification.

Erf Coulomb/request-shape follow-up (2026-11-19)
---------------------------------------------

Reviewed installed PySCF 2.15 `lib/vhf/nr_direct_dot.c:nrs8_ji_s1kl`
and `nrs8_li_s1kj`, CPU distinct-permutation contraction and resident device
contraction. The existing implementation already maintains both unscaled J/K
histories even when a request omits one output. Added the single-method unit
`CudaExactJK.ErfCoulombRequestShapeReuse`: nonsymmetric def2-SVP water erf
J and scaled K against CPU, J-only/K-only/both transitions across incremental
steps, then zero density without reset. All requested entries must be finite
and within 1e-8 Ha. The unchanged nine offline-pin and two geometry units
were revalidated in the same call; no production numerical change was needed.

One helper call, run `20261119-134221-4f296d`, job `job-d7wdj5fk`,
NVIDIA A100 80GB PCIe sm_80: final JSON `status=passed`, `exit_code=0`,
`cancel=ok`; 12/12 tests, 34.36 s total, new test 0.53 s. The benchmark
passed all five matrices at maximum error 6.39488e-14 Ha. Cold complete wall
1261.65 ms includes 192.672 ms setup; warm walls 1051.16/1051.26/1051.26 ms,
resident events 1050.93/1051.01/1051.02 ms. Owned device workspace totals
78,303,832 bytes. No local build tree was created. Public DFT integration,
forces, moments and SPICE acceptance remain separate pending work.

Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^CudaExactJK\.(WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|AdmissionAndReset|ChangedGeometryNonsymmetricFull|ChangedGeometryNonsymmetricErf|ErfCoulombRequestShapeReuse)$' --cmake-flags=-DATV_BUILD_BENCHMARKS=ON --run 'cmake --build /work/build --target bench_gaussian_jk_erf -j 16 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /work/build/bin/bench_gaussian_jk_erf'
```

CPU integration revalidation against loop/dft c0e85f675 (2026-11-19)
-----------------------------------------------------------------

Merged current `loop/dft` without conflicts in `d77be98d2`. The existing
CPU implementation, generator, pins and qualification units already cover
this request; no CPU or CUDA source/test changes were needed. Offline
regeneration reproduced the matrix header byte-for-byte and all JSON
metadata except the invocation's temporary output path. The checked-in CPU
reference pins used by CUDA were retained without changes.

A fresh host-recipe Release configuration (local MolPy, HF/tests ON,
CUDA/PW/GPW OFF, OpenBLAS) and build of only `atomiverse atv_tests` with
32 jobs succeeded. After the build, the anchored three-case CTest command
above passed 3/3: cached 2.48 s, bounded 3.19 s, invalid controls 0.01 s;
total 7.17 s with eight OpenMP threads and one BLAS thread. An early CTest
invocation during configuration found no tests and provides no acceptance
evidence; the completed-build run supplies the results reported here.
The build tree was removed after validation. No CUDA helper calls were made;
CUDA revalidation is unrun in this CPU step. Public KS energies, forces,
moments and SPICE remain outside this fixed-density matrix qualification.


CUDA screening-control qualification (2026-11-19)
------------------------------------------------

CUDA molecular J/K screening control (2026-11-19): the existing resident
ExactJK twin now has a setup-only switch disabling exact-zero density screening
for independent qualification. Seven new units pass on Lavas A100 sm_80:
four H2O/H2O+ def2-TZVPPD full/erf spin-pin cases (including zero beta),
screened/unscreened sparse nonsymmetric full/erf contractions with repeated
overwrite, and bounded workspace/admission controls. Finite matrices agree
with the same offline PySCF pins and CPU ExactJK within 1e-8 Ha; fresh
zero-beta outputs are checked for exact zero. Setup still owns all storage;
contraction/history updates remain on device. Three helper calls were made:
the first passed, the second failed compilation from duplicate test declarations,
and the corrected final call passed 7/7 in 21.86 s. Final run
`20261119-154947-3e2c73`, job `job-4lrq7gtr`, JSON `status=passed`, exit 0,
`cancel=ok`. No local build tree was created. This qualifies private J/K only;
public RKS/UKS SCF energies, forces, moments and SPICE remain pending.

The private `prepare(..., stream, density_screening)` argument defaults to
`true`; `false` bypasses only the resident exact-zero touched-density predicate,
without changing the integral or eightfold contraction algorithm. The workspace
unit checks the exact O(channels * n²) history increment, insufficient-budget
rejection preserving the prepared owner, and the 256-lane allocation cap.

Exact final helper command (only the seven new cases):

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets 'atomiverse atv_tests_cuda' --ctest-re '^CudaExactJK\.(UnscreenedWaterPins|UnscreenedWaterZeroBetaPins|UnscreenedCationPins|UnscreenedCationZeroBetaPins|ScreenedUnscreenedFull|ScreenedUnscreenedErf|BoundedWorkspaceAdmission)$'
```

CPU integration revalidation against loop/dft dfdb43a2e (2026-11-19)
-----------------------------------------------------------------

Reused the existing item worktree. Merging current `loop/dft` required one
benchmark-registration conflict resolution: retained the item J/K benchmark
and both landed Gaussian grid benchmarks. No CPU/CUDA production or test
changes were needed. Offline regeneration reproduced the checked-in matrix
header byte-for-byte; JSON metadata matched except the temporary output
invocation. Existing CPU reference pins were retained for CUDA comparisons.

The supplied host Release recipe (local MolPy, HF/tests ON, CUDA/PW/GPW OFF,
OpenBLAS) built only `atomiverse atv_tests` successfully with 32 jobs. The
anchored three-case command above passed 3/3 with eight OpenMP threads and
one BLAS thread: cached 2.64 s, bounded 3.35 s, invalid controls 0.01 s;
CTest total 7.57 s. The build tree was removed after validation. No CUDA
helper call was made; CUDA revalidation is unrun in this CPU step. Public
KS energies, forces, moments and SPICE remain outside this qualification.

Eight-channel and rejected-request qualification (2026-11-19)
----------------------------------------------------------

The item branch already contained the resident ExactJK implementation; no
production numerical change was needed after the latest CPU integration.
Added `EightChannelsFullPins` and `EightChannelsErfPins` at the exact
eight-channel workspace minimum. Each channel has a distinct scaled total
density and exchange prefactor (negative, zero or positive). Request order
reverses on the incremental step, including a populated-to-zero channel.
All J/K entries are finite and agree with identical-density CPU ExactJK
within 1e-8 Ha. Bare J and full/erf K additionally agree with linear
combinations of the unchanged offline spin pins within 1e-8 Ha.
`InvalidRequestsPreserveHistory` rejects null inputs, absent outputs, invalid
channels/scales and within/across-request aliases before any publication,
then checks the retained history. The shared test buffer supports the
eight-channel input/output count; all existing item units were revalidated.

One helper call built only `atomiverse atv_tests_cuda` on NVIDIA A100 80GB
PCIe sm_80 and passed 22/22 scoped tests in 61.43 s. New units took
2.56/2.56/0.41 s, below the unchanged per-unit limit. Final run
`20261119-164222-a06405`, job `job-szxkh7gw`: JSON `status=passed`,
`exit_code=0`, `cancel=ok`. No local build tree was created. This certifies
private fixed-density J/K only; public KS E/F/moments and SPICE acceptance
remain pending. Exact last command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets 'atomiverse atv_tests_cuda' --ctest-re '^CudaExactJK\.(WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|AdmissionAndReset|ChangedGeometryNonsymmetricFull|ChangedGeometryNonsymmetricErf|ErfCoulombRequestShapeReuse|UnscreenedWaterPins|UnscreenedWaterZeroBetaPins|UnscreenedCationPins|UnscreenedCationZeroBetaPins|ScreenedUnscreenedFull|ScreenedUnscreenedErf|BoundedWorkspaceAdmission|EightChannelsFullPins|EightChannelsErfPins|InvalidRequestsPreserveHistory)$'
```

CPU integration revalidation against loop/dft 3d7ecd542 (2026-11-19)
-----------------------------------------------------------------

Reused the existing item worktree and merged current `loop/dft` without
conflicts in `102c48b87`. CPU implementation, offline generator and unit
coverage were already present; no CPU production or test change was needed.
Offline regeneration using the documented command reproduced the compiled
matrix fixture byte-for-byte, so the checked-in pins were retained.

A fresh host-recipe Release configuration (HF ON, CUDA/PW/GPW OFF, OpenBLAS,
local MolPy) built only `atomiverse atv_tests` successfully with `-j 16`.
The anchored three-case `GaussianJKSpinPins` CTest command above passed 3/3:
cached 2.49 s, bounded 3.24 s, invalid controls 0.01 s; total 7.24 s.
The build tree was removed after validation. No CUDA helper call was made in
this CPU step; historical CUDA results were not rerun. Full SCF energies,
forces, multipoles and SPICE acceptance remain separate capabilities.

Matched CUDA/CPU timing and steady graph validation (2026-11-19)
--------------------------------------------------------------

The resident implementation was already present. Added exactly two tests in
`tests/cuda/scf/test_exact_jk.cu`: `CudaExactJK.SteadyComputeStepKernelGraph`
and `CudaExactJKBench.WaterAndCationCompleteFrozenDensity`. The former
captures warmed compute/step as kernel-only graph nodes and checks three
replays with fixed workspace. It does not claim whole-process allocator
profiling. The latter checks all five complete matrices on both populated-spin
water/cation fixtures against CPU and the unchanged PySCF pins at <=1e-8 Ha.
It emits one timing line for the summed two-system workload. Warm calls use
complete density overwrite, never unchanged-density incremental work.
See the benchmark timing document for exact boundaries.

One helper call built `atomiverse atv_tests_cuda`, passed both exact CTest
names (0.49/6.35 s, 7.12 s total), then passed the separate timing invocation
(7.696 s). Returned JSON: `status=passed`, `exit_code=0`, nonempty `bench`,
`cancel=ok`, run `20261119-173126-198ffc`, job `job-m462pkhl`, NVIDIA A100
80GB PCIe. Its parsed timing line is:

```text
ATV_BENCH H2O_H2Oplus cpu_s=0.277161697 device_s=1.048518849 cold_device_s=2.820437899
```

No local build tree was created. Only these two newly added tests were run in
this step; earlier unit results remain their dated records. No full RKS/UKS
SCF energy, analytic force, moment or SPICE qualification follows.
Exact last validation command (stdout/stderr saved outside the worktree):

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets "atomiverse atv_tests_cuda" --ctest-re '^(CudaExactJK.SteadyComputeStepKernelGraph|CudaExactJKBench.WaterAndCationCompleteFrozenDensity)$' --run 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /work/build/tests/atv_tests_cuda --gtest_filter=CudaExactJKBench.*' > /root/data/dft-loop/gaussian-jk-erf-cuda-bench-unit-run1.json 2> /root/data/dft-loop/gaussian-jk-erf-cuda-bench-unit-run1.stderr
```

CPU integration revalidation against loop/dft 96b526cb3 (2026-11-19)
-----------------------------------------------------------------

Merged current `loop/dft` without conflicts in `6b5b89890`; both sides'
landed behaviour is retained. The CPU counterpart, generator and three
qualification units were already present, so no CPU production/test changes
were needed. Offline regeneration using the documented exact command above
reproduced both the matrix header and JSON metadata byte-for-byte. The
existing CPU reference pins used by CUDA were retained.

A fresh supplied host Release configuration (local MolPy, HF/tests ON,
CUDA/PW/GPW OFF, OpenBLAS) successfully built only `atomiverse atv_tests`
with `-j 16`. The anchored three-case command above passed 3/3 with eight
OpenMP threads and one BLAS thread: cached 2.64 s, bounded 3.39 s, invalid
controls 0.01 s; total 7.74 s. The finite complete-matrix and <=1e-8 Ha
assertions are unchanged. The build tree was removed after validation.
No CUDA helper call was made in this CPU stage; current CUDA qualification
is unrun (blocked in this stage), and historical CUDA records above are not
new evidence. Full SCF energies, forces, multipoles and SPICE acceptance
remain separate pending capabilities.

SPICE-sized CUDA/CPU qualification (2026-11-19)
----------------------------------------------

The retained engine now admits up to 4096 setup-reserved scratch lanes (128
minimum); reset invalidates history with a kernel. The expanded graph unit
captures compute, step, reset and step as kernel-only nodes. New shared-density
and wide-workspace units retain the existing offline water/cation spin pins.

The replacement timing unit uses neutral SPICE 2.0.1 group 135046734,
conformer 0: a 20-atom aminoether, 483 real spherical def2-TZVPPD AOs. Generate
the checked-in seven-matrix binary and provenance record offline with:

```sh
/root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_jk_spice.py --spice /root/data/spice/SPICE-2.0.1.hdf5 --output tools/pyscf_oracle/pins/gaussian_jk_spice.bin
```

Both the independent md5sum check and the generator's full-file check verify
SPICE MD5 bfba2224b6540e1390a579569b475510. The oracle is PySCF 2.15.1,
8 threads: cold complete call 55.38841056 s; best of three warm 55.32474922 s.
These are offline oracle-host timings, not a matched-host CPU/PySCF speed
comparison. Tests read only the in-repo binary and never invoke PySCF.

Exact validation command (one helper call):

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --targets 'atomiverse atv_tests_cuda' --ctest-re '^CudaExactJK\.(WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|WideWorkspacePins|AdmissionAndReset|ChangedGeometryNonsymmetricFull|ChangedGeometryNonsymmetricErf|ErfCoulombRequestShapeReuse|UnscreenedWaterPins|UnscreenedWaterZeroBetaPins|UnscreenedCationPins|UnscreenedCationZeroBetaPins|ScreenedUnscreenedFull|ScreenedUnscreenedErf|BoundedWorkspaceAdmission|EightChannelsFullPins|EightChannelsErfPins|InvalidRequestsPreserveHistory|SteadyComputeStepKernelGraph|RestrictedSharedDensityPins)$' --run 'OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /work/build/tests/atv_tests_cuda --gtest_filter=CudaExactJKBench.*'
```

Run 20261119-183145-49aa15, job job-rz7dljp8, NVIDIA A100 80GB PCIe sm_80:
JSON status=passed, exit_code=0, cancel=ok, nonempty bench. All 25 enumerated
correctness units pass in 67.46 s. The timing unit passes in 1217.582 s,
checking all five finite matrices against both offline PySCF and CPU at
1e-8 Ha on every device trial; CPU is also checked against every oracle matrix
on each trial. CPU timing uses 8 OMP/OpenBLAS threads.

```text
ATV_BENCH SPICE_135046734_conf0_def2TZVPPD cpu_s=58.17320503 device_s=245.3526702 cold_device_s=246.1027223
```

CUDA is 4.22 times slower than CPU on these complete-call boundaries; no
speedup is claimed. Timing never sets a pass threshold. Warm CUDA includes
upload, both contractions, retrieval and final wait; cold also includes
caller/device setup. See benchmarks/perf/scf/gaussian-jk-erf.md for boundaries.
No local build tree was created. Matched-host CPU/PySCF timing, full public
RKS/UKS SCF energy/forces/moments and SPICE reference-level acceptance remain
separate pending qualification work.
# CPU reference refresh (2026-11-19)

The retained branch was merged cleanly with `loop/dft` at `799bf4bd8`.
CPU ExactJK functionality was already present; no CPU implementation code or
test logic changed in this reference refresh. The dedicated offline generator
was rerun with def2-TZVPPD, H2O/H2O+, omega 0.3 and zero-beta cases. Matrix
values are unchanged. Provenance now requires and hashes libcint v6.2.0
`cint2e.c`, `g2e.c`, `rys_roots.c` and `cart2sph.c`, alongside the existing
PySCF sources and binary hashes.

Fresh Release configuration used the user-specified local MolPy checkout,
HF/tests ON, CUDA/PW/GPW OFF and OpenBLAS. Build command:
`cmake --build /root/data/dft-loop/build/gaussian-jk-erf-cuda --target atomiverse atv_tests -j 16`.
With OMP and OpenBLAS threads fixed at one, the anchored CTest expression
`^GaussianJKSpinPins\.(CachedFullAndErf|BoundedFullAndErf|InvalidWorkspaceAndRequests)$`
passed 3/3 in 8.42 seconds. Cached/direct total J, full spin K and erf spin K
retain finite component comparisons at <=1e-8 Ha, including zero beta,
changed/restored densities and exchange-scale history changes.

Overall item status is blocked: `tests/cuda/scf/test_exact_jk.cu:484`
registers `CudaExactJKBench.SpiceCompleteFrozenDensity` as a timing unit,
contrary to project-contract section 1 and this task's requirement to keep
timing outside CTest. Per section 9 this CPU reference step stops at that
CUDA-side blocker. The standalone benchmark also still needs the requested
two-molecule matched complete-call boundaries and separate PySCF timing.
No CUDA helper calls, benchmark runs or performance qualification occurred
in this step. Historical CUDA passes do not qualify this merged head.
The local build tree was removed after verification.

## Current integration reconciliation (2026-11-19)

Merged `loop/dft` at `4e1e6848a` into the retained item branch without
resetting either branch. The integration branch's cooperative Gaussian ERI
batch API and its tests/benchmark are retained unchanged. The retained J/K
owner's older contraction engine is separated as private `GaussianJKERI`,
with its implementation under `cuda/scf/internal/`; J/K tests use that
owner's workspace accounting. This preserves both implementations during
CPU reference qualification. It does not qualify the old J/K engine for the
required cooperative batches, tile reductions or CUDA speed gate.

CPU production ExactJK files are identical to `loop/dft`. Regenerating the
requested H2O/H2O+ def2-TZVPPD full/erf spin pins, including zero beta,
produces byte-identical matrices (SHA256
`f18001822b4f2f11d761a6a751f02958868e4a6ca43001e2942d60c10180184c`).
Only the recorded command gains the explicit libcint-source argument.
The cached and bounded units additionally move one H atom, contract, then
reprepare the original geometry and check every restored J/full-K/erf-K
component against the offline pins at 1e-8 Ha. Both sides' landed exchange
unit tests remain registered.

This CPU stage does not execute CUDA. Historical CUDA results above are not
validation of this merged source. The CUDA stage must move the timing body
at `tests/cuda/scf/test_exact_jk.cu:484` into `benchmarks/perf/scf/`, replace
the one-thread J/K contraction with cooperative screened quartet batches
and tile reductions, and pass numerical, residency and >=1x speed gates
through the supplied Lavas wrapper. The historical 245.35 s device versus
58.17 s CPU complete-call result fails that speed gate; no CUDA exemption
is claimed. The unrelated Gaussian erf batch performance follow-up already
landed on `loop/dft` and remains preserved.

Current CPU verification: the supplied Release configure recipe and
`cmake --build /root/data/dft-loop/build/gaussian-jk-erf-cuda --target atomiverse atv_tests -j 16`
succeed. With `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, this scoped command
passes 5/5 in 10.33 s:

```sh
ctest --test-dir /root/data/dft-loop/build/gaussian-jk-erf-cuda --output-on-failure -R '^(GaussianJKSpinPins\.(CachedFullAndErf|BoundedFullAndErf|InvalidWorkspaceAndRequests)|Wb97mEnergy\.(RestrictedFullAndErfSpinExchange|UnrestrictedFullAndErfSpinExchange))$'
```

The three requested GaussianJKSpinPins units take 3.55/4.21/0.04 s.
The two integration exchange units take 0.31/0.34 s. All retain the original
finite-component and 1e-8 Ha gates. No PySCF is called by tests. The local
build tree is removed at the end of this CPU stage. CUDA helper calls: zero.

CPU pin refresh against loop/dft fd51236f1 (2026-11-19)
-----------------------------------------------------

Merged integration into the retained item branch without conflicts, preserving
its dedicated J/K CMake ownership and landed ERI/grid work. The CPU counterpart
was already implemented; no production CPU or CUDA code or test source changed.
Refreshed only the offline generator/reference panel and this record. The
original four compiled matrix cases are byte-for-byte unchanged; an appended
H2O-restricted case uses identical alpha/beta densities. The existing cached
and bounded units iterate over all five cases, retaining every finite-entry
and absolute 1e-8 Ha assertion, incremental history, scale changes and geometry
reset controls. JSON includes the generator/source hashes, explicit AO labels
and shell offsets, and the updated density recipe.

Regenerated with the command at the top of this document, additionally passing
`--libcint-source /root/data/dft-loop/oracle-src/libcint-v6.2.0`, with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Verified original case ordering,
AO offsets, output SHA256 and restricted spin electron counts. PySCF remains
an offline generator only.

Fresh supplied host Release recipe (HF/tests ON, CUDA/PW/GPW OFF, OpenBLAS,
local MolPy) built only `atomiverse atv_tests` with `-j 32`. The exact anchored
three-case CTest command above passed 3/3 at OMP=8/BLAS=1: cached 4.44 s,
bounded 5.24 s, invalid controls 0.03 s, total 11.48 s. The build tree was
removed after validation. No CUDA wrapper call was made. CUDA implementation,
device tests, timing harness repair/speed qualification and SPICE observable
acceptance belong to subsequent stages; this record establishes only the CPU
frozen-density reference panel.

## Cooperative CUDA J/K validation (2026-11-20): blocked on speed

ExactJK now owns the landed `GaussianErfERI` engine directly. The separate
`GaussianJKERI` class and duplicated serial ERI implementation are removed.
Immutable shell/primitive-pair/working-AO transform data and full-Coulomb
Schwarz bounds are prepared once. Canonical quartets traverse bounded
cooperative scratch lanes without a molecular rank-four allocation. CUB
reduces resident density bounds; Cooperative Groups reduces contributions by
output channel and matrix destination before global accumulation. Histories,
clearing, screening and contraction remain stream-ordered kernel work.

The former `CudaExactJKBench.SpiceCompleteFrozenDensity` timing unit is
removed. `bench_gaussian_jk_erf`, registered with `atv_add_bench`, now measures
matched CPU and CUDA complete five-matrix calls for water, its cation and the
20-atom/483-AO SPICE fixture. Setup and diagnostics go to stderr; exactly one
ATV_BENCH line goes to stdout. All matrices are finite and checked at 1e-8 Ha
against offline PySCF pins and the matched CPU path. Inputs are resident;
complete device calls include clearing, density bounds, screening, integrals,
transforms, both spin contractions, output publication, retrieval and final
completion. No runtime oracle or SCF is used.

Final wrapper run `20261120-000400-081e3d` on NVIDIA A100 80GB PCIe sm_80:
`status=passed`, exit 0, 33/33 scoped units pass in 26.04 s, nonempty bench,
`diagnostic.cleanup_verified=true`, and `cancel=ok (molq cleaned up the sandbox)`.
The graph test verifies kernel-only compute/step/reset capture and replay.
The same process uses 16 allocated CPUs, OMP_NUM_THREADS=16 and
OPENBLAS_NUM_THREADS=16 without thread binding overrides.

| System | Best warm CPU s | Best warm CUDA s | Cold CUDA s | CPU setup s | CUDA setup s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water | 0.028939254 | 0.061332327 | 0.063456355 | 0.004646859 | 0.200764654 |
| Cation | 0.028861134 | 0.061372398 | 0.061349258 | 0.004040074 | 0.012591576 |
| SPICE 135046734 conf0 | 30.29733931 | 96.42665858 | 96.52233989 | 0.986776322 | 0.022734469 |

The required SPICE complete-call speedup is **0.31420086x**, below **1x**.
This item is **blocked**, despite the successful numerical wrapper result.
The bounded scheduler/contraction at `src/cuda/scf/gaussian_erf_eri.cu`
requires further complete-call optimization and another authorized validation
budget. The unrelated 1.1298x ERI-panel measurement is not used as acceptance.
No public CUDA RKS/UKS SCF, force, moment or SPICE observable qualification
follows from this private primitive. No local build tree was created.

Four validation invocations were made: an initial argument-parsing rejection
(`--cmake-flags` required `=`), followed by three GPU sandbox submissions.
Run `20261119-234512-3e2e88` failed 16/33 units because index-only reductions
mixed output channels under divergent permutation traversal; channel-aware
partitioning fixes this without changing tolerances. Run
`20261119-235531-7114bf` failed compilation because this CUDA 13 CUB lacks
`cub::Max`; a density maximum operation passed to CUB fixes compatibility.
Both sandboxes have verified cleanup. Raw logs remain outside the repository
under `/root/data/dft-loop/runs/gaussian-jk-erf-cuda/`.

Exact last validation command:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --cmake-flags=-DATV_BUILD_BENCHMARKS=ON --targets 'atomiverse atv_tests_cuda bench_gaussian_jk_erf' --ctest-re '^(CudaExactJK.WaterMinimumWorkspace|CudaExactJK.WaterZeroBetaMinimumWorkspace|CudaExactJK.CationMinimumWorkspace|CudaExactJK.CationZeroBetaMinimumWorkspace|CudaExactJK.WaterBatchedWorkspace|CudaExactJK.WaterZeroBetaBatchedWorkspace|CudaExactJK.CationBatchedWorkspace|CudaExactJK.CationZeroBetaBatchedWorkspace|CudaExactJK.WideWorkspacePins|CudaExactJK.AdmissionAndReset|CudaExactJK.ChangedGeometryNonsymmetricFull|CudaExactJK.ChangedGeometryNonsymmetricErf|CudaExactJK.ErfCoulombRequestShapeReuse|CudaExactJK.UnscreenedWaterPins|CudaExactJK.UnscreenedWaterZeroBetaPins|CudaExactJK.UnscreenedCationPins|CudaExactJK.UnscreenedCationZeroBetaPins|CudaExactJK.ScreenedUnscreenedFull|CudaExactJK.ScreenedUnscreenedErf|CudaExactJK.DistantSchwarzFull|CudaExactJK.DistantSchwarzErf|CudaExactJK.BoundedWorkspaceAdmission|CudaExactJK.EightChannelsFullPins|CudaExactJK.EightChannelsErfPins|CudaExactJK.InvalidRequestsPreserveHistory|CudaExactJK.SteadyComputeStepKernelGraph|CudaExactJK.RestrictedSharedDensityPins|CudaGaussianErfERI.Def2TZVPPDCartesian|CudaGaussianErfERI.Def2TZVPPDSpherical|CudaGaussianErfERI.RejectsInvalidInput|CudaGaussianErfERI.ResidentBatchGraph|CudaGaussianErfERI.ScreeningBoundary|CudaGaussianErfERI.Screening)$' --run /work/build/bin/bench_gaussian_jk_erf
```

## CPU reference requalification against loop/dft d9ac4cfe6 (2026-11-20)

The retained `b88dd7efa` branch was forward-merged with `loop/dft` in
`71bffd901`. Resolved the benchmark/test CMake and roadmap insertion
conflicts by keeping both sides' registrations and evidence. CPU J/K
production algorithms, all five water/cation cases, and every existing
finite-entry/absolute 1e-8 Ha assertion are unchanged. Cached/bounded units
still cover independent spins, restricted and zero-beta controls, incremental
density changes, exchange scales and genuine geometry reset/restoration.
No CUDA J/K source or device test changed in this CPU stage.

The supplied water/cation regeneration command reproduces both header and
JSON byte for byte. Header SHA256 is
`94ae6acc3a8d631b3f8416c81e3ef561bc7bd69d6f17a8887c55e6edee943f0f`.
A separate provenance audit verifies PySCF 2.15.1, the five case identities,
the output hash and all 32 recorded generator/PySCF/libcint/source/binary
hashes against the local reference installation.

SPICE-2.0.1 passes `md5sum -c SPICE-2.0.1.hdf5.md5`. The supplied
single-thread offline command also completed:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_jk_spice.py --spice /root/data/spice/SPICE-2.0.1.hdf5 --threads 1 --output tools/pyscf_oracle/pins/gaussian_jk_spice.bin
```

Compared the complete binary and each matrix byte for byte with the retained
eight-thread reference. Header/atom records and Pa/Pb are identical. The
five output matrices have the following differences; none approaches the
unchanged 1e-8 Ha gate:

| Matrix | Maximum absolute difference (Ha) |
| --- | ---: |
| J | 1.7053025658242404e-13 |
| Ka | 3.9745984281580604e-14 |
| Kb | 4.6629367034256575e-14 |
| La | 2.853273173286652e-14 |
| Lb | 2.7533531010703882e-14 |

All non-timing/non-output-hash provenance fields are identical, and all five
recorded generator/PySCF source hashes independently match the local files.
The refreshed single-thread binary SHA256 is
`a0991a6e06e4daea94ddc98dcf19ef5b610c1f1c889b4ef921d573817b3c6cee`.
Its sidecar records the four offline oracle calls (405.320391 s cold;
367.124918/367.898505/367.396226 s warm). These are pin-generation timings,
not matched native/PySCF or CUDA speed evidence. The three offline helper
units were rechecked successfully against the refreshed binary.

The fresh supplied Release/OpenBLAS/MolPy recipe uses the repository's C++20
setting, HF/tests ON and CUDA/PW/GPW OFF. Only `atomiverse atv_tests` were
built initially. The exact requested scoped command passes 3/3 at one
OMP/OpenBLAS thread (cached 3.97 s, bounded 4.54 s, invalid controls 0.01 s;
CTest total 10.33 s):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ctest --test-dir /root/data/dft-loop/build/gaussian-jk-erf-cuda --output-on-failure -R '^GaussianJKSpinPins\.(CachedFullAndErf|BoundedFullAndErf|InvalidWorkspaceAndRequests)$'
```

Added the standalone CPU timing pair
`benchmarks/perf/scf/bench_gaussian_jk_erf_cpu.cpp` / `.py`, registered with
`atv_add_bench`. After enabling `ATV_BUILD_BENCHMARKS`, built only
`atomiverse atv_tests bench_gaussian_jk_erf_cpu`; the native CLI and truncated
fixture rejection pass. Three new scoped offline helper units pass without
importing PySCF:

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -m unittest benchmarks.perf.scf.test_gaussian_jk_erf_cpu.GaussianJKCpuHarness -v
```

The pair prepares separate matched-setting CPU/PySCF cold/three-warm
measurements on the 20-atom SPICE frozen-density system for CPU verification;
these new timings have not been measured in this implementation stage.
See the [timing boundaries and command](../../benchmarks/perf/scf/gaussian-jk-erf.md#separate-cpupyscf-timing-pair).
No timing is registered with CTest. CUDA wrapper calls in this stage: zero.
The complete CUDA capability remains pending with its three recorded speed
stops (latest 0.3142x versus required >=1x); the output-shell-pair tile/CUB
research plan is retained for the CUDA stage. No new stop is introduced.
The local build tree was removed after these checks; raw configure/build
logs remain outside the repository under `/root/data/dft-loop/`.


## CUDA output-pair partial qualification (2026-11-20)

The private ExactJK implementation replaces molecular output scatter atomics
with CTA-owned bounded matrix partials and output-pair gathers. CUB logical
four-lane WarpReduce publishes each matrix entry in a fixed shard order.
Each screened quartet is evaluated once per operator and reused across the
requested spin channels. Full-Coulomb and erf roots remain separate; no
molecular rank-four cache is introduced. Requested J/K masks are device
history-validity bits, so adding a previously omitted output rebuilds that
requested history from the current density. The borrowed stream and
setup-only allocation contract are unchanged; compute/step/reset enqueue
kernels only. Public Frame classes and their entries are untouched.

The additional offline nonsymmetric fixture uses PySCF 2.15.1
`pyscf/scf/hf.py::get_jk(hermi=0)` (Apache-2.0), with independently signed
alpha/beta AO matrices in def2-TZVPPD through f. Two water cases cover
populated and zero beta; each records J, full K-alpha/beta and erf K-alpha/beta.
It is generated outside the tests with:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python tools/pyscf_oracle/pin_gaussian_jk_erf.py --molecules H2O --include-zero-beta --nonsymmetric --output tests/cpu/scf/pins/gaussian_jk_erf_nonsymmetric.h
```

The new header SHA256 is
`180afd80263e185f552cbec3c491b4bf0b174e71cf3e5605a09560f22df93564`.
Its sidecar records densities, basis/AO ordering, `hermi=0`, command and
32 generator/PySCF/libcint source/binary hashes, all verified against the
reference installation. Both the new two-case header and original five-case
header regenerate byte for byte. The original sidecar is refreshed for the
extended generator, with unchanged numerical pins.

CUDA units consume these checked-in pins without calling PySCF. They also
compare with CPU ExactJK using explicit `(i,j)` matrix assignment; flat
assignment had hidden a row/column-order assumption for nonsymmetric inputs.
New output-mask units cover reordered channel slots and J-only/K-only/both
transitions at unchanged, changed, zero and restored densities. The kernel-
only graph control now captures these transitions before reset/replay.
Workspace admission includes every channel/worker matrix partial; original
screening, reuse, eight-channel and standalone ERI controls retain their
finite / absolute 1e-8 Ha component bounds.

Retained-baseline hardware profiling is **blocked**. Wrapper runs
`20261120-125709-4b58af` and `20261120-132132-41474f` both fail with Nsight
Compute exit 9 because a driver profiling resource is unavailable. Even
LaunchStats/Occupancy with clock control disabled cannot run. The baseline
kernels match `aad5ec3cd` byte for byte; atomic stalls, recurrence/scratch
traffic, transform cost and actual occupancy remain unmeasured. No dominant
cost is inferred. This cause has two stops, separate from speed stops.
See [algorithm, timing and profiling evidence](../../benchmarks/perf/scf/gaussian-jk-erf.md#output-pair-partial-research-2026-11-20).

The fourth/final CUDA invocation selects exactly 31 J/K and six affected ERI
unit cases, with the standalone timing target outside CTest:

```sh
/root/data/dft-loop/bin/lavas-cuda-test --worktree /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda --cmake-flags '-DATV_BUILD_BENCHMARKS=ON -DCMAKE_CUDA_FLAGS=-lineinfo' --targets 'atomiverse atv_tests_cuda bench_gaussian_jk_erf' --ctest-re '^(CudaExactJK\.(NonsymmetricFMatrixPins|NonsymmetricFZeroBetaPins|WaterMinimumWorkspace|WaterZeroBetaMinimumWorkspace|CationMinimumWorkspace|CationZeroBetaMinimumWorkspace|WaterBatchedWorkspace|WaterZeroBetaBatchedWorkspace|CationBatchedWorkspace|CationZeroBetaBatchedWorkspace|WideWorkspacePins|AdmissionAndReset|ChangedGeometryNonsymmetricFull|ChangedGeometryNonsymmetricErf|ErfCoulombRequestShapeReuse|SelectedOutputHistoryFullPins|SelectedOutputHistoryErfPins|UnscreenedWaterPins|UnscreenedWaterZeroBetaPins|UnscreenedCationPins|UnscreenedCationZeroBetaPins|ScreenedUnscreenedFull|ScreenedUnscreenedErf|DistantSchwarzFull|DistantSchwarzErf|BoundedWorkspaceAdmission|EightChannelsFullPins|EightChannelsErfPins|InvalidRequestsPreserveHistory|SteadyComputeStepKernelGraph|RestrictedSharedDensityPins)|CudaGaussianErfERI\.(Def2TZVPPDCartesian|Def2TZVPPDSpherical|RejectsInvalidInput|ResidentBatchGraph|ScreeningBoundary|Screening))$' --run /work/build/bin/bench_gaussian_jk_erf
```

The wrapper's source/build paths are `/work/src` and `/work/build`;
its scoped build is
`cmake --build /work/build -j 16 --target atomiverse atv_tests_cuda bench_gaussian_jk_erf`.
OMP/OpenBLAS threads are the wrapper default 16 on the same host for both
backends; no binding is set. Every timed compute call rebuilds all five
matrices; the cold and three warm water/cation/SPICE results are checked
against CPU and offline pins without relaxing the 1e-8 Ha component gate.
The harness emits exactly one ATV_BENCH line to stdout, reports trials and
workspace to stderr and never fails on the timing ratio.

Final batch `20261120-135152-743ff9` returns `status=passed`, exit 0,
37/37 tests (30.18 s), nonempty bench and verified sandbox deletion.
Water/cation/SPICE cold and all three warm five-matrix checks pass; maximum
observed benchmark error is 5.959932097e-11 Ha. SPICE warm CPU/CUDA is
30.17481947/80.35350921 s, cold CUDA 80.37327073 s: **0.3755258453x**,
which fails the required >=1x speed gate. The retained 1,024-worker variant
uses 24,390,449,744 logical workspace bytes. Setup reports 255 registers per
thread, 560/2,192 local bytes per thread and theoretical occupancy 12.5%;
these are resource limits, not active-occupancy/traffic/stall measurements.

The earlier 512-worker partial candidate also passes 37/37 and all five
matrices (`20261120-132219-785f81`, CPU/CUDA 30.42502124/86.86517813 s,
cold CUDA 86.94154963 s, 12,220,493,536 workspace bytes). Its 0.35025567x
and the final 0.3755258453x add two speed stops to the retained three:
**five speed stops total**, with **two separate driver-resource profiling
stops**. The two retained-source profiling controls are not extra speed
qualification attempts. This execution makes exactly four wrapper calls;
all four diagnostics confirm sandbox deletion, and no job remains running.
No local build tree was created. The item remains blocked with repeat-stop
ranking; public CUDA RKS/UKS energies, forces, moments and total SPICE
acceptance are not qualified by these private frozen-density contractions.

## CPU reference refresh against loop/dft b1e6111eb (2026-11-20)

Reused the retained worktree/branch at `4bbd9e22c` and forward-merged
`loop/dft` at `b1e6111eb` as `024c31a05`. Only the ledger conflicted; its
current compacted-kernel priority and completed production-replay status
coexist with both retained histories. Production CPU sources match integration
exactly. CPU/device algorithms, unit sources, public classes and entries,
integral mathematics, spherical normalization and AO ordering are unchanged.
This stage refreshes the existing CPU reference pins for the later CUDA work.

Executed the requested offline recipes from the item worktree:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_gaussian_jk_erf.py --basis def2-tzvppd --molecules H2O H2O+ --omega 0.3 --include-zero-beta --output tests/cpu/scf/pins/gaussian_jk_erf.h
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_gaussian_jk_erf.py --basis def2-tzvppd --molecules H2O --omega 0.3 --include-zero-beta --nonsymmetric --output tests/cpu/scf/pins/gaussian_jk_erf_nonsymmetric.h
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B tools/pyscf_oracle/pin_gaussian_jk_spice.py --spice /root/data/spice/SPICE-2.0.1.hdf5 --threads 1 --output tools/pyscf_oracle/pins/gaussian_jk_spice.bin
```

Both five-case and two-case water headers reproduce byte for byte, with the
previous SHA256 values `94ae6acc3a8d631b3f8416c81e3ef561bc7bd69d6f17a8887c55e6edee943f0f`
and `180afd80263e185f552cbec3c491b4bf0b174e71cf3e5605a09560f22df93564`.
Each sidecar retains all scientific fields and 32 verified generator/PySCF/
libcint source/binary hashes; only command arguments and JSON object key
ordering change. The signed nonsymmetric panel retains populated/zero beta,
independent signed alpha/beta matrices, `hermi=0` and orbital f coverage.

The full HDF5 `md5sum -c` passes. The SPICE binary also reproduces byte for
byte: unchanged atom records, both densities and every J/Ka/Kb/La/Lb entry,
with SHA256 `a0991a6e06e4daea94ddc98dcf19ef5b610c1f1c889b4ef921d573817b3c6cee`.
All non-timing metadata and all five recorded source hashes are identical.
Only its sidecar's oracle timing fields refresh: one-thread cold
387.494808 s, warm 407.080198/374.056042/370.234762 s. These pin-generation
samples are separate from the matched native/PySCF benchmark.

Fresh Release configuration uses the supplied MolPy/OpenBLAS recipe and the
repository's C++20 default:

```sh
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S /mdata/lijichen/dft-loop/wt/gaussian-jk-erf-cuda -B /root/data/dft-loop/build/gaussian-jk-erf-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF -DBLA_VENDOR=OpenBLAS -DATV_BUILD_BENCHMARKS=ON
cmake --build /root/data/dft-loop/build/gaussian-jk-erf-cuda --target atomiverse atv_tests bench_gaussian_jk_erf_cpu -j 24
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 ctest --test-dir /root/data/dft-loop/build/gaussian-jk-erf-cuda --output-on-failure -R '^GaussianJKSpinPins\.(CachedFullAndErf|BoundedFullAndErf|InvalidWorkspaceAndRequests)$'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python -B -m unittest benchmarks.perf.scf.test_gaussian_jk_erf_cpu.GaussianJKCpuHarness.test_checked_in_fixture benchmarks.perf.scf.test_gaussian_jk_erf_cpu.GaussianJKCpuHarness.test_corrupt_fixture_rejected benchmarks.perf.scf.test_gaussian_jk_erf_cpu.GaussianJKCpuHarness.test_absolute_finite_component_gate -v
```

All three targets build. Exactly three native units pass (3.96/4.60/.01 s,
10.16 s CTest total), retaining every original finite / 1e-8 Ha assertion,
incremental update, exchange-scale, zero-beta and geometry-reset control.
The three offline helper units pass against the refreshed fixture, including
malformed-input and nonfinite/over-threshold negative controls. Tests call no
PySCF. The initial benchmark target invocation with benchmarks OFF was
rejected; enabling the existing CMake option resolves that one local command
failure. No source or test was changed to repair it.

The existing separate CPU/PySCF pair is now measured on the 20-atom/483-AO
SPICE system at eight matched OMP/OpenBLAS threads, without OMP binding.
Native/PySCF cold and best-warm ratios are 1.328754998/1.067042533 (<=10x,
no exemption). Maximum native/PySCF errors are 5.958277266e-11 /
1.669775429e-13 Ha, below 1e-8 for every component on all four complete calls.
[All samples, setup, memory, timing boundaries and exact command](../../benchmarks/perf/scf/gaussian-jk-erf.md#separate-cpupyscf-timing-pair)
are separate from CTest. The measured frozen input has the same binary hash
as the refreshed pin. Raw audit JSON, build/test logs, benchmark JSON and
native artifact hashes remain under
`/root/data/dft-loop/verification/gaussian-jk-erf-cuda-cpu-b1e6111eb/`.

The CPU reference stage passes. Its one build-option rejection is resolved,
with zero active CPU stops. CUDA code/tests were not changed or run:
zero wrapper calls, zero new CUDA stops, and zero attempts of the required
compacted/angular-class/direct-atomic redesign. The retained capability
remains speed-blocked with five speed stops and two separate profiling stops;
the operator's new rank-1 plan supersedes historical profiling-first/CUB plans.
Public CUDA KS and full SPICE observable acceptance remain pending. The newly
created local build tree is removed after validation.
