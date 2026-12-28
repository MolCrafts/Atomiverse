---
name: atomiverse-cluster
description: Sets up the cluster build environment for Atomiverse and runs CPU or CUDA builds and tests as batch jobs on the cluster, the aarch64 GH200 node or a long-lived GPU devbox. Use when building on the cluster, hitting libopenblas.so.0 or GLIBCXX errors, or running anything CUDA.
---

# atomiverse-cluster

Interactive cluster builds need Lmod and the right runtime paths; CUDA runs
only on the GH200 node. AGENTS.md `## Build and gates` (Cluster) owns the
rules, `docs/developer/project-contract.md` the full recipe.

## Steps

1. **Use a login shell.** Run interactive builds with `bash -lc '...'` so
   `module` is defined; never pipe `module load`.
2. **Load the CPU environment.** Inside that shell:

   ```bash
   module load buildenv-gcc/2026.03-mpich
   export OPENBLAS_ROOT="$OPENBLASDIR"
   export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
   export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
   ```

3. **Point at molpy.** Keep `ATV_MOLPY_PATH` (default `../molpy`) on one
   checkout for both `molcxx/` and the `molpy/` wheel.
4. **Send full builds to a batch job.** Use `.agents/skills/atomiverse-cluster/cpu_job.sh`, configured
   by `ATV_CMAKE_FLAGS`, `ATV_TARGETS` and `ATV_CTEST_RE` (knobs in its
   header); never write a new script per task.
5. **Run CUDA work on a GPU host.** Either the GH200 batch path,
   `.agents/skills/atomiverse-cluster/gpu_job.sh` with the same knobs (it loads
   `GPU/buildenv-gcccuda/2026.03-cu13.0`), or a long-lived devbox through
   `benchmarks/framework/devbox/atv_devbox.py`: `sync NAME`, then
   `run NAME [--gpu-lock] -- cmake --workflow --preset cuda-unit`
   (`--gpu-lock` serializes GPU use on a shared box; `pull NAME REMOTE_REL
   LOCAL` copies results back). For timing and Nsight work, prefer
   `python -m benchmarks perf run|ab` / `profile nsys|ncu` with
   `--cluster atv-NAME`: it does sync, `run --gpu-lock` and pull for you
   (`--build-dir` and `--out` relative to the repository; see
   `docs/developer/profiling.md`, Workflow).
6. **Run the multi-GPU tests on a box with that many GPUs.** They are
   registered only for `-DATV_TEST_GPUS=<count>` (AGENTS.md, Testing): on a
   2-GPU devbox,
   `run NAME -- 'export ATV_CUDA_ARCHITECTURES=120; cmake --preset cuda-unit
   -DATV_TEST_GPUS=2 && cmake --build build-cuda-unit -j48 && ctest
   --test-dir build-cuda-unit -L multigpu --output-on-failure'` (then
   `-L cuda` for the whole CUDA suite; GH200 batch: `ATV_TEST_GPUS` knob of
   `gpu_job.sh`). The sync-free step loop of `cuda::md::MultiGpu` is checked
   with the `md.multi-gpu-nve` case (`python -m benchmarks profile nsys --case md.multi-gpu-nve --cluster mg`):
   no synchronize and no blocking `cudaMemcpy` inside the `multi_gpu/run`
   range.
7. **Never hard-code the GPU architecture.** Set
   `ATV_CUDA_ARCHITECTURES` for the target card (90 GH200, 120 RTX 5090,
   80 A100); `gpu_job.sh` and the `cuda-unit` / `cuda-perf` presets read it.
8. **Submit and inspect through `molq`.** Use the public `molq` CLI (see
   `molq --help`) within the authorized budget; reuse a running job and
   never resubmit when unsure whether a submission landed.
9. **Time BLAS paths unbound.** Never set `OMP_PROC_BIND` / `OMP_PLACES`
   for SCF, GPW, plane-wave or DFTB SCC timing.

## Done when

- the build links and runs without `libopenblas.so.0` / `GLIBCXX` errors
- the job's ctest selection passed and its job reference is reported
- no duplicate job was submitted
