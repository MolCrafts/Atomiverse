---
name: atomiverse-cluster
description: Builds and tests Atomiverse as a batch job on a cluster, and runs CUDA builds and tests on a GPU host. Use when building on a cluster, hitting libopenblas.so.0 or GLIBCXX errors, or running anything CUDA.
---

# atomiverse-cluster

The recipe and the build options are in `docs/developer/project-contract.md`, "Build & test";
the rules in AGENTS.md, "Build and gates".

## Steps

1. **Write the environment of the cluster once**, in a file outside the repository: load the
   modules of the compiler, CMake, BLAS, FFTW and, on a GPU node, CUDA. Use a login shell
   (`bash -l`) so that `module` exists, and never pipe `module load`: the pipe runs it in a
   subshell. Check that `rustc -vV` names the CPU of the node that builds.
2. **Submit the job from the repository root.** `cpu_job.sh` configures, builds and tests;
   `gpu_job.sh` does the same with CUDA. Their knobs are in the header of `cpu_job.sh`:

   ```bash
   export ATV_ENV_FILE="$HOME/atomiverse-env.sh"
   sbatch -n 16 -t 00:40:00 .agents/skills/atomiverse-cluster/cpu_job.sh
   sbatch --gpus 1 -c 8 -t 01:00:00 .agents/skills/atomiverse-cluster/gpu_job.sh
   ```

   Change a run with `ATV_CMAKE_FLAGS`, `ATV_TARGETS` and `ATV_CTEST_RE`; never write a new
   script for a task.
3. **On a GPU host without a scheduler**, run `cmake --workflow --preset cuda-unit`, or
   `.github/check.py cuda`. Run one job at a time on a card.
4. **Name the GPU** in `ATV_CUDA_ARCHITECTURES` (80 A100, 90 GH200, 120 RTX 5090). The
   presets and the job read it.
5. **Multi-GPU tests** are registered only for the devices that `ATV_TEST_GPUS` counts:

   ```bash
   export ATV_CUDA_ARCHITECTURES=120
   cmake --preset cuda-unit -DATV_TEST_GPUS=2
   cmake --build --preset cuda-unit
   ctest --test-dir build-cuda-unit -L multigpu --output-on-failure
   ```

6. **Measure** with `atv_perf` and Nsight as in `docs/developer/profiling.md`.
7. **Stay in the budget the user gave.** Look at the queue before you submit, use a running
   job again, and never submit twice because the answer to the first submission was unclear.

## Done when

- the job ends with `status=0` and its ctest selection was not empty
- the report names the job, the commit and the GPU
