# Native performance harnesses

Native timing is one executable, `atv_perf`, plus a few standalone harnesses
that have not migrated yet (the tables below). None of them is registered with
CTest, and none passes or fails on timing: a performance claim is a
`python -m benchmarks perf compare` (or `perf ab`) verdict between results
recorded on one named GPU model.

Everything is declared in [`CMakeLists.txt`](CMakeLists.txt), built only with
`-DATV_BUILD_BENCHMARKS=ON`, into `<build>/bin`.

## atv_perf

`atv_perf` links every case whose CMake gates hold; a CPU-only build still
builds it with the CPU cases. Ask the binary what it holds:

```sh
cmake --build "$BUILD" --target atv_perf
"$BUILD/bin/atv_perf" list                 # id [backend, scope] summary, variants
"$BUILD/bin/atv_perf" run --case 'md.*' --variant lj-nve --threads 1 --json out.json
```

`run` options: `--case GLOB` (required), `--variant V` (default: each case's
first), `--size N`, `--steps N`, `--repeats N=5`, `--warmup N=1`,
`--threads N` (sets `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS`), `--device K`,
`--timing off|components|scopes|trace` (attaches the engine's
`atomiverse.profile/1` to the result), `--profile` (opens
`cudaProfilerStart/Stop` around the samples and an NVTX range
`atv_perf/sample/<k>` around each, for Nsight; not combinable with `--timing`),
`--json PATH|-` and `--artifacts DIR`. Exit code 0 when every case is `ok`,
1 when a check failed (`wrong_answer`), 2 on an error or a usage error.

Each result (schema `atomiverse.perf-result/1`) holds the case, its
parameters, every timed sample with its unit count, the checks (`oracle`,
`cpu_twin`, `invariant`), metrics, artifacts, and device (CUDA), host and
build fingerprints, including the git SHA and whether the binary embeds SASS
for the device. A result with no `cpu_twin` or `oracle` check is
*unverified*: it reports raw times and never a ratio.

A case is `ATV_PERF_CASE(s, {id, backend, scope, summary, variants, threshold,
floor_seconds})` in a source listed by `atv_perf_cases(SOURCES ... REQUIRES ...)`;
the harness API is [`harness/perf.h`](harness/perf.h). Scopes: `warm_e2e`
(complete warm call), `steady_loop` (steps of a resident loop), `kernel`,
`difference` (a long run minus a short one).

| Case | Source | Gate | Variants | One sample |
| --- | --- | --- | --- | --- |
| `md.residency` | `md/residency.cu` | CUDA, MD, KSPACE, EVALUATE, MINIMIZER | `lj-nve` … `ethane-rattle` (11) | `--steps` (400) steady CUDA MD steps of a `--size`³ (16) melting liquid; checks: initial energy against `cpu::Evaluate`, NVE drift for `lj-nve`; artifact `final_state` (hex floats) |
| `minimize.lbfgs` | `md/residency.cu` | as above | `lbfgs`, `lbfgs-ls` | CUDA L-BFGS: a 200+`--steps` iteration run minus a 200 iteration run (unverified) |
| `semiempirical.nddo-forces.cold` | `semiempirical/nddo_forces.cu` | CUDA, SEMIEMPIRICAL, EVALUATE, FP64 | `am1 rm1 mndo pm3` | fresh CUDA method, `forces()` |
| `semiempirical.nddo-forces.resident` | `semiempirical/nddo_forces.cu` | as above | `<method>-fixed\|moving` | `--steps` (20) resident Evaluate steps |
| `semiempirical.nddo-forces.cpu-cold` | `semiempirical/nddo_forces_cpu.cpp` | SEMIEMPIRICAL | `am1 rm1 mndo pm3` | fresh CPU method, `forces()` |
| `semiempirical.nddo-forces.cpu-warm` | `semiempirical/nddo_forces_cpu.cpp` | SEMIEMPIRICAL | `<method>-fixed\|moving` | `--steps` (20) calls on one CPU method |

The workflow around it (run, compare, A/B, Nsight, remote GPU devboxes) is in
[docs/developer/profiling.md](../../docs/developer/profiling.md):

```sh
python -m benchmarks perf run --build-dir "$BUILD" --case md.residency --variant all --out build/perf/a
python -m benchmarks perf compare build/perf/a build/perf/b
python -m benchmarks profile nsys --build-dir "$BUILD" --case md.residency --audit residency --out build/perf/nsys
```

## Standalone harnesses

These print wall times or their own JSON. The *Gate* column lists the CMake
options that must be `ON` in addition to `ATV_BUILD_BENCHMARKS`. Scripts under
[`../compare/`](../compare) use several of these binaries to compare
Atomiverse with external engines. `count_allocations` and the MPI harnesses
(`run_atv_gaff`, `fd_check`) stay separate executables by design.

```sh
cmake --build "$BUILD" --target <binary>
"$BUILD/bin/<binary>" ...
```

### md

Every md target also needs `ATV_BUILD_MD`, `ATV_BUILD_POTENTIALS` and
`ATV_BUILD_NEIGHBOR`.

| Binary | Source | Gate | Measures | Run |
| --- | --- | --- | --- | --- |
| `bench_lj_cpu` | `md/bench_lj_cpu.cpp` | (md only) | CPU MD timing and initial/one-step force checks. Models: LJ fcc, EAM Cu (fcc) and SW+LJ Si (diamond); orthorhombic or triclinic cell. Runs under MPI when Atomiverse is built with `ATV_USE_MPI`. `eam` and `sw-lj` need `ATV_BUILD_MOLPY`. Driven by `compare/lj-lammps`. | `bench_lj_cpu NSIDE WARM STEPS THREADS OUTPUT_PREFIX [nested] [lj\|eam\|sw-lj] [--tilt XY XZ YZ]` writes `OUTPUT_PREFIX.*` LAMMPS inputs and per-stage dumps. |
| `bench_nacl_ewald` | `md/bench_nacl_ewald.cpp` | (md only) | Small dense Coulomb MD: 512-ion molten NaCl (Petravic & Delhommelle 2003), `PairBorn` (Tosi–Fumi) + `CoulLong` + `KSpaceEwald`, `GearPC` with the Gauss isokinetic (or configurational) thermostat. Prints ms/step per component (real-space pair, k-space, integrator, thermostat, neighbor list, other) and a `BENCH` line. States `liquid` (1500 K, L = 25.4904 Å, 1 fs) and `fluid` (3200 K, L = 49.8957 Å, 0.5 fs); settings `paper` (κ = 1.8π/L, cutoffs L/2, \|k\| ≤ 6·2π/L, skin 2 Å) and `accuracy` (cutoff 8 Å, α = 3/8 Å⁻¹, accuracy 1e-6, skin 0.5 Å). Driven by `compare/nacl-ewald-lammps`. | `bench_nacl_ewald liquid\|fluid paper\|accuracy THREADS STEPS WARM [--thermostat gauss\|config] [--lammps PREFIX]`; `config` times the configurational thermostat (its T_C1 curvature counts as thermostat); `--lammps` writes the initial state and the same model as LAMMPS input. |
| `run_atv_gaff` | `md/run_atv_gaff.cpp` | `ATV_USE_MPI`, `ATV_BUILD_KSPACE` | MPI GAFF MD: `lj/cut/coul/long` + PPPM, Nosé–Hoover NVT/NPT and optional SHAKE on H bonds. Also a single-point force dump. Driven by `compare/gaff-liquid` and `compare/gaff-peo-lammps`. | `mpirun -np N run_atv_gaff --data D [--ff F] [--steps N --warmup N] [--npt] [--shake] [--mesh K]`, or `--single-point --alpha A --mesh K --forces-out FILE`. The full flag list is in the source header. |
| `fd_check` | `md/fd_check.cpp` | `ATV_USE_MPI`, `ATV_BUILD_KSPACE` | Compares the analytic force with a central finite difference for the fused `lj/cut/coul/long` + PPPM pair path, using two opposite charges in a cubic box. | `mpirun -np 1 fd_check` |
| `bench_nonbonded_style` | `md/bench_nonbonded_style.cu` | `ATV_BUILD_CUDA` | Single-GPU LJ NVE on the OpenMM cluster/tile engine. Prints ms/step, M atom·steps/s and energy. Driven by `compare/lj-lammps` and `compare/gaff-peo-openmm`. | `bench_nonbonded_style [N_or_nside=10000] [steps=50] [warmup=10]`. A first argument ≥ 1000 is an atom count; a smaller one is the lattice side. |
| `bench_multi_gpu_force` | `md/bench_multi_gpu_force.cu` | `ATV_BUILD_CUDA` | Two-GPU forward halo plus combined LJ and bonded force evaluation on a bonded grid. Needs ≥ 2 visible GPUs. | `bench_multi_gpu_force [iterations=100] [warmup=10]` |
| `bench_multi_gpu_md` | `md/bench_multi_gpu_md.cu` | `ATV_BUILD_CUDA` | Two-GPU `run_nve_pe` on a drifting bonded LJ lattice (migration every reneighbor). Its step loop is the `multi_gpu/run` NVTX range, the window of the iron-law-10 nsys check (no host sync, no blocking copy). Needs ≥ 2 visible GPUs. | `bench_multi_gpu_md [side=32] [steps=200] [reneigh=10]` |
| `bench_gaff` | `md/bench_gaff.cu` | `ATV_BUILD_CUDA`, `ATV_BUILD_KSPACE`, `ATV_BUILD_EVALUATE` | CUDA GAFF PEO: initial forces, then timed NVE with PME. Optional per-term isolation, an energy-drift series and a per-component profile (`profile=1`: CUDA-event interval per launch, graphs off). Driven by `compare/gaff-peo-openmm`. | `bench_gaff INPUT OUTPUT [steps=100] [warmup=10] [all\|nonbonded\|bond\|angle\|dihedral] [samples=3] [drift_every=0] [profile=0]` writes `OUTPUT`, `OUTPUT.final`, `OUTPUT.drift` (only when `drift_every` > 0) and `OUTPUT.profile.json` (only when `profile=1`; schema `atomiverse.profile/1`). |

`md/mps_pack.sh OUT BUILD_DIR...` measures MPS packing throughput: K = 1, 2,
4 and 8 concurrent `atv_perf run --case md.residency` processes on one GPU,
for every listed build tree. `md/residency/compare.py A B` compares two
`final_state` artifacts bitwise, for example from a build before and after a
change.

### minimize

Every minimize target also needs `ATV_BUILD_MINIMIZER`, `ATV_BUILD_POTENTIALS`
and `ATV_BUILD_NEIGHBOR`.

| Binary | Source | Gate | Measures | Run |
| --- | --- | --- | --- | --- |
| `bench_minimize_cpu` | `minimize/bench_minimize_cpu.cpp` | (minimize only) | CPU `Minimize` wall time per iteration for L-BFGS, CG and FIRE, and force-phase launch counts (initial, line-search trial, committed). `rosen` is a chained Rosenbrock with an O(N) force, so its time is optimizer and driver overhead. `lj` is a perturbed fcc Lennard-Jones crystal with a neighbor list. The criterion never converges, so every run uses the full budget unless the optimizer stops itself. Prints one `BENCH` line with the best of `REPEATS` and the final energy. | `bench_minimize_cpu rosen\|lj N_or_NSIDE lbfgs\|cg\|fire ITERS THREADS REPEATS`. For `lj` the size is the fcc side (4·side³ atoms); `THREADS=0` keeps the runtime default. |

### scf

Every scf target also needs `ATV_BUILD_HF`.

| Binary | Source | Gate | Measures | Run |
| --- | --- | --- | --- | --- |
| `bench_hf_cpu` | `scf/bench_hf_cpu.cpp` | (hf only) | CPU RHF/UHF/ROHF/GHF complete calls. Each sample uses a fresh Frame and method and prints one JSON line with energy, iterations, optional forces and seconds. Set `ATV_BENCH_MPI=1` for collective J/K, and `ATV_LOG_LEVEL=debug` for J/K phase logs. | `bench_hf_cpu METHOD BASIS SYSTEM WATERS THREADS REPEATS CACHE_MB FORCES`. `BASIS` is `sto3g` or `def2svp`; `SYSTEM` is `water`, `h2`, `o2` or `h3`; `THREADS=0` keeps the runtime default. |
| `bench_mp2_cpu_vs_cuda` | `scf/bench_mp2_cpu_vs_cuda.cu` | `ATV_BUILD_CUDA` | Complete RHF + canonical MP2 calls on STO-3G water chains, CPU against CUDA, for a first call and repeated calls. | `bench_mp2_cpu_vs_cuda MAX_WATERS[1..32] WARM_REPEATS[1..100] cpu\|cuda\|both [scf_tol=1e-10] [workspace_mib=4096]` |

`scf/profile_hf_cpu.py --binary "$BUILD/bin/bench_hf_cpu" --out DIR [--threads N] [--repeats N] [--validate]`
runs `bench_hf_cpu` beside live PySCF. It writes per-case logs and
`DIR/results.json`, which include the exact-J/K build, J/K and SCF-loop phase
times. The default runs a 16-water STO-3G chain and 4- and 8-water def2-SVP
chains with 4000 MB and 0 MB budgets for both engines. It verifies the
actual cached and streamed paths. The def2-SVP chains also run with
analytic forces under `--validate`. PySCF checkpoint
writes are disabled for this in-memory comparison. It needs NumPy, PySCF and
threadpoolctl. `DIR` must not exist yet;
keep it under `build/` or outside the tree.

### pw

| Binary | Source | Gate | Measures | Run |
| --- | --- | --- | --- | --- |
| `bench_pw_large_cell` | `pw/bench_pw_large_cell.cu` | `ATV_BUILD_PW`, `ATV_BUILD_CUDA` | CPU against CUDA plane-wave SCF wall time on Si supercells: the 8-atom diamond cube replicated `n_rep` times per axis. The timer covers `run(frame)` only. | `bench_pw_large_cell UPF N_REP cpu\|cuda\|both [ecut_ry=15] [k_mesh=1] [tol=1e-6] [max_iter=100]` |

### semiempirical

Every semiempirical target also needs `ATV_BUILD_SEMIEMPIRICAL`. Each one
requires `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The CUDA targets also
require FP64 storage, work and CUDA precision:

- `ATV_CUDA_PREC_MODE=double`
- `ATV_REAL_STORAGE=double`
- `ATV_REAL_WORK=double`

| Binary | Source | Gate | Measures | Run |
| --- | --- | --- | --- | --- |
| `bench_nddo_allocations` | `semiempirical/nddo_forces/count_allocations.cpp` | (semiempirical only) | C++ `new` counts and requested bytes for NDDO derivative primitives and complete public CPU force calls. | `bench_nddo_allocations OUTPUT.json [AM1\|RM1\|MNDO\|PM3]` |
| `bench_nddo_energy` | `semiempirical/nddo_energy/run.cu` | `ATV_BUILD_CUDA`, `ATV_BUILD_EVALUATE` | AM1/RM1 energy and charge calls, CPU against CUDA, including a resident Evaluate loop. | `bench_nddo_energy OUTPUT.json [am1\|rm1\|both] [waters] [warm] [profile]` |

See [`semiempirical/nddo_forces/README.md`](semiempirical/nddo_forces/README.md)
and [`semiempirical/nddo_energy/README.md`](semiempirical/nddo_energy/README.md)
for the timing boundaries, the checks and the Nsight captures. `semiempirical/nddo_forces/run.py` times the same CPU force
calls through the Python package.
