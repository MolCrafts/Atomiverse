---
name: atomiverse-cluster
description: >-
  Configure a cluster environment and run Atomiverse CPU, CUDA or MPI builds and tests.
  Use for batch jobs, GPU selection, profiling, or OpenBLAS and GLIBCXX loader errors.
compatibility: >-
  Requires an Atomiverse checkout, Bash, CMake 3.25+, a C++20 compiler, Rust, molpy,
  BLAS and FFTW. GPU runs need CUDA and suitable hardware. Batch submission needs
  the site's scheduler and an authorized allocation.
---

# Build and test Atomiverse on a cluster

Start at the checkout root. Read the [build options](../../../docs/developer/project-contract.md)
and [build rules](../../../AGENTS.md#build-and-gates). For test design and selection
see [atomiverse-test](../atomiverse-test/SKILL.md).

## Prepare the node

1. Confirm the revision, backend, required tests, hardware and resource budget.
   Check the queue and reuse an existing job when possible. If submission is
   uncertain, inspect the scheduler before trying again. Use one job per GPU.
2. Keep site settings in a trusted shell file outside the repository. Set
   `ATV_ENV_FILE` to its absolute path. Both templates source it in a login shell.
   Load the [development toolchain](../../../AGENTS.md#development-toolchains),
   CMake, BLAS, FFTW and any MPI and CUDA modules there. Use matching
   `CC` and `CXX` or a CMake toolchain file. Verify the compiler version on
   the compute node. Give each toolchain a distinct `ATV_BUILD_DIR` if retaining builds.
   Never pipe `module load`. Check `rustc -vV` against the build node and put
   the intended `nvcc` on `PATH` for CUDA. For missing `libopenblas.so.0` or
   `GLIBCXX` symbols check the compiler runtime and `LD_LIBRARY_PATH`.
   The runner adds `LIBRARY_PATH` to the loader path.
3. Use the same molpy checkout and Rust toolchain for the CXX bridge and
   Python wheel. Set `ATV_MOLPY_PATH` if the checkout is outside `../molpy`.

## Choose the job

Submit [the CPU template](scripts/cpu_job.sh) or [the GPU template](scripts/gpu_job.sh)
from the repository root. Keep [the shared runner](scripts/run_job.sh) in the same
checkout. Pass resource requests to the scheduler. Both templates enable HF,
PW, GPW and KSpace by default. With Slurm, choose one authorized command below
and adapt it to the queue. PBS jobs use `PBS_O_WORKDIR`.

```bash
export ATV_ENV_FILE="$HOME/atomiverse-env.sh"
sbatch -c 16 -t 00:40:00 .agents/skills/atomiverse-cluster/scripts/cpu_job.sh
sbatch --gpus 1 -c 8 -t 01:00:00 .agents/skills/atomiverse-cluster/scripts/gpu_job.sh
```

| Selection | Settings |
| --- | --- |
| CPU units | CPU template defaults exclude CUDA, MPI and regression labels |
| CUDA units | GPU template defaults to the CUDA label and excludes regressions |
| MPI | Set `ATV_CTEST_LABEL=mpi` to enable MPI and select its tests. Supply the required ranks |
| A custom label | `ATV_CTEST_LABEL` replaces the default selection with a CTest `-L` regular expression. Enable any needed build options explicitly |
| Two GPUs | Allocate two devices and set `ATV_TEST_GPUS=2` and `ATV_CTEST_LABEL=multigpu` |

`ATV_CTEST_RE` narrows the selection by name. For example, use `^mpi_communication_`
with the MPI label. A filter that matches nothing fails. Set the literal `^$`
only to build or profile without testing. Set `ATV_CTEST_JOBS` for CTest
concurrency (default 8) and `CMAKE_BUILD_PARALLEL_LEVEL` for compilation.

## CUDA without a scheduler

On a GPU host use `cmake --workflow --preset cuda-unit` or
`python3 .github/check.py cuda`. Set `ATV_CUDA_ARCHITECTURES` for the GPU,
for example 80 for A100, 90 for GH200 or 120 for RTX 5090. Configure
`ATV_TEST_GPUS` for the actual allocation (default 1). For two devices:

```bash
cmake --preset cuda-unit -DATV_TEST_GPUS=2 &&
  cmake --build --preset cuda-unit &&
  ctest --test-dir build-cuda-unit --no-tests=error -L multigpu --output-on-failure
```

For CUDA numerics also test `mixed` and `single` values of `ATV_CUDA_PREC_MODE`
in separate builds.

## Reuse a build or profile a run

- `ATV_CMAKE_FLAGS` and `ATV_TARGETS` accept whitespace-separated arguments.
  Use the default build unless all selected executables are current.
- The default private build directory is removed on exit. Set `ATV_KEEP_BUILD=1`
  to retain it or `ATV_BUILD_DIR` to use an existing directory, which is preserved.
  Never share a writable tree between running jobs or across toolchains.
- `ATV_RUN` executes a trusted Bash command after CTest, even on test failure.
  It can use `$BUILD`. Never interpolate untrusted input. For benchmarks request
  the node exclusively, set `ATV_CMAKE_FLAGS=-DATV_BUILD_BENCHMARKS=ON`,
  `ATV_TARGETS=atv_perf`, `ATV_CTEST_RE='^$'` and `ATV_RUN='"$BUILD/bin/atv_perf" list'`.
  Follow [the profiling workflow](../../../docs/developer/profiling.md#workflow)
  for measurements and Nsight. Leave `OMP_PROC_BIND` and `OMP_PLACES` unset
  when timing BLAS-bound paths.

## Verify the outcome

Report the job reference, revision, hardware, compiler and version, configuration, selected tests,
counts and exit status. For a test job require a nonempty selection and
`status=0`. A staged copy may carry a [source stamp](../../../cmake/AtvSourceStamp.cmake).
If the revision is unknown, avoid attributing results to a commit.

After changing the templates run [the offline check](scripts/check_jobs.sh)
with Bash and CMake 3.25+. It uses real CTest in a temporary project and
requires no scheduler or GPU.
