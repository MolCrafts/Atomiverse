# Native performance cases

Native timing is one executable, `atv_perf`, holding every case below, plus
two executables that stay separate by design (the last section). None of
them is registered with CTest, and none passes or fails on timing: a
performance claim compares results recorded in turn on one named GPU model.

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

The cases named `-cuda` run on the GPU backend of the build, CUDA or HIP.

`run` options: `--case GLOB` (required), `--variant V` (default: each case's
first), `--size N`, `--steps N`, `--repeats N=5`, `--warmup N=1`,
`--threads N` (sets `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS`), `--device K`,
`--param KEY=VALUE` (repeatable; a case-specific option, listed per case
below; a key the case does not read is an error),
`--timing off|components|scopes|trace` (attaches the engine's
`atomiverse.profile/1` to the result), `--profile` (opens
`cudaProfilerStart/Stop` around the samples and an NVTX range
`atv_perf/sample/<k>` around each, for Nsight; not combinable with `--timing`, an error in a HIP build),
`--json PATH|-` and `--artifacts DIR` (artifact files are named
`<case>--<variant>.<name>`). Exit code 0 when every case is `ok`, 1 when a
check failed (`wrong_answer`), 2 on an error or a usage error. Under
`mpiexec` (a build with `ATV_USE_MPI`) every rank runs the case and rank 0
reports.

Each result (schema `atomiverse.perf-result/2`) holds the case, what was
timed (`timed`: a driver, or a component and its host), its
parameters (`size`, `steps`, ..., and `options`: every `--param` the case
read, defaults included), every timed sample with its unit count, the checks
(`oracle`, `cpu_twin`, `invariant`), metrics, artifacts, and device (CUDA),
host and build fingerprints, including the git SHA and whether the binary
embeds SASS for the device. A result with no `cpu_twin` or `oracle` check is
*unverified*: it reports raw times and never a ratio.

A case is `ATV_PERF_CASE(s, {id, backend, scope, summary, variants, threshold,
floor_seconds})` in a source listed by `atv_perf_cases(SOURCES ... REQUIRES ...)`;
the API of a case is [`core/perf.h`](core/perf.h). A case times any driver, or any
component mounted in one, with [`Timer`](core/timer.h); work that is neither goes
through `Session::measure`. Scopes: `warm_e2e`
(complete warm call), `steady_loop` (steps of a resident loop), `kernel`,
`difference` (a long run minus a short one).

The *Gate* column lists the CMake options a case needs besides
`ATV_BUILD_BENCHMARKS`; *FP64* is `ATV_CUDA_PREC_MODE=double` with
`ATV_REAL_STORAGE=ATV_REAL_WORK=double`. Defaults are in parentheses.

### component

`vibration.mass-weighting-cpu` profiles the mass-weighting component of a
spring network cycling through Fe, Cu, Br, I and Au. Each sample batches
512 weightings. Divide the component seconds by the number of calls to get
the time per weighting, including the early returns on all 6N displacement passes.
The reference is the IUPAC 2013 table and the harmonic stretch formula.

```sh
"$BUILD/bin/atv_perf" run --case vibration.mass-weighting-cpu --variant mixed-heavy --size 256 --steps 512 --threads 1 --warmup 1 --repeats 5 --json -
```

For 100 soft-core switches, time `window.switching_work(frames, [(i/100)**2 for i in range(101)])`
with `time.perf_counter` on 100 prelabelled copies of `argon(37).frame()`
(50,653 atoms at 0.02071 Å⁻³). Use metal units, `LJSoft(0.0104, 3.4, 8.5)`
and `NeighborList(8.5, 0.3)`. One thread on AMD EPYC 9655 took 3.010 s
(best of five after one warm-up). The fixed-coordinate reference is the
closed-form endpoint difference, with no separate program to time.

For H-REMD, time `h.run(frame, 6)` with `time.perf_counter` on three
`argon(37)` replicas (50,653 atoms each, 18 disjoint consecutive type-1
bonds per line of 37, 24,642 bonds). In metal units use
`HRemd([0.2, 0.6, 1], 120, 0.001, 5, 11, 0.1, units="metal")`,
`LJSoft(0.0104, 3.4, 8.5, 0.5, 2)`, `Harmonic([0, 0.2], [0, 3.64])` and
`NeighborList(8.5, 0.3)`. One thread on AMD EPYC 9655 took 2.027 s
(best of five fresh ladders after one warm-up, excluding setup of the input).
The canonical weight ratio has a closed form with no executable to time.

Each `ATV_COMPONENT` row times one component inside a stock driver. A sample
sums the profile time for that component across all its phases.
[`components/host.h`](components/host.h) chooses the driver and checks
from what the component declares.

| Component | Driver | Checks |
| --- | --- | --- |
| force or energy term | MD on a distorted lattice, dt 1e-5 | CUDA: energy and forces of the CPU twin; CPU: forces are the gradient of the energy |
| integrator, thermostat, observer, ... | MD of a Lennard-Jones liquid | the state stays finite |
| optimizer | Minimize on a Lennard-Jones crystal, restarted per sample | the energy does not rise |

Use `atv_perf list` to see the compiled cases. Most liquid and lattice cases
use reduced units, density 0.8 and `--size`³ atoms. The water case counts
molecules and the cylindrical pore takes the number of axial layers.
For `md.wall-region-cpu`, every sample starts a fresh trajectory from the
same pore. The timer includes neighbor construction and the full Verlet run.
With `--timing components`, the JSON profile covers all measured repeats
and excludes warm-up. For example, `--steps 10 --repeats 3` reports 30 steps.
Use `component.wall.region-cpu` for the wall force alone.

- For a shared case, include the component headers in
  [`catalog_cpu.cpp`](components/catalog_cpu.cpp) and
  [`catalog_cuda.cu`](components/catalog_cuda.cu). Add one `ATV_COMPONENT` row
  to [`catalog.h`](components/catalog.h) for both `component.<name>-cpu`
  and `component.<name>-cuda`.
- For a CPU-only case, add a source under [`catalog_cpu/`](components/catalog_cpu/)
  with `#include "../case_cpu.h"`, the component header and its row.
  Add one sorted `atv_perf_cases` line with the required domains to
  [`cases.cmake`](cases.cmake). Including `catalog.h` here would register
  the shared cases twice.

### md

`atv_perf run --case md.metad-multi-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5 --json -`
took 0.865087 s at best for 50,653 atoms on one AMD EPYC 9655 thread (one-minute load 126.69).
The same liquid through Python `md.run(frame, 100)` after zero-step setup took 0.600503 s
at best (one thread, load 124.63). Use metal units, density 0.0177 Å⁻³, LJ ε = 0.0104 eV,
σ = 3.4 Å, cutoff 8.5 Å, skin 2 Å and timestep 0.001 ps. The distance, angle and torsion
on successive prefixes of tags (1, 2, 39, 1408) use widths (0.5 Å, π/6, π/3), initial height
0.1 eV, 300 K, factor 10 and pace 2. Barducci et al. (2008), Eq. 3 supplies a closed form for accuracy only.

`atv_perf run --case md.opes-1d-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5 --json -`
took 0.540294 s at best on one AMD EPYC 9655 thread (one-minute load 261.77) for 50,653 atoms.
The metal-unit liquid at 0.0177 Å⁻³ uses LJ ε = 0.0104 eV, σ = 3.4 Å, cutoff 8.5 Å, skin 2 Å
and a 0.001 ps step. Bias the distance between tags 1 and 2 with width 0.25 Å, 300 K,
barrier 0.25 eV, factor 10 and pace 2. The reference is the closed form of Invernizzi
and Parrinello (2020), Eqs. 5, 7, 8 and SI 9–10, for accuracy only.

Use `atv_perf run --case md.rmsd-metadynamics-cpu --variant short-blocks --size 37 --steps 100 --threads 1 --warmup 1 --repeats 1 --json -`
to time 100 one-step calls. Use `--variant rmsd` for one 100-step call.
Each sample starts with empty history and retains it between calls. The 50,653-atom
metal-unit LJ liquid at 0.0177 Å⁻³ uses an 8.5 Å cutoff, 2 Å skin and 0.001 ps step.
Fit the central 19³ atoms (6,859) with a 0.1 eV initial hill, 0.25 Å width,
300 K and bias factor 10. Pace 2 deposits 49 hills on steps 3, 5, …, 99.
This closed-form check has no reference runtime.

Best seconds in five alternating rounds on one AMD EPYC 9655 thread, with
profiling off and setup excluded. One-minute load ranged from 160 to 193
for native runs, 134 to 173 for Python LJ and 153 to 238 for Python dimers.

| System and calls | dev `7662a33a89` | Before `6f48c518fd` | After `1392a02013` |
| --- | ---: | ---: | ---: |
| LJ, 50,653 atoms, native `short-blocks` | 0.918628 | 0.909760 | 0.813567 |
| LJ, 50,653 atoms, native `rmsd` | 0.590954 | 0.516742 | 0.524968 |
| LJ, 50,653 atoms, Python 100 × 1 | 1.578462 | 1.493016 | 1.464528 |
| LJ, 50,653 atoms, Python 1 × 100 | 0.955347 | 1.090502 | 0.918936 |
| Dimers, 50,000 atoms, Python 500 × 1 | 5.907449 | 6.150126 | 5.317145 |
| Dimers, 50,000 atoms, Python 1 × 500 | 0.345253 | 0.334758 | 0.282824 |

For Python, set `md.enable_profiling("off")` and warm up for five steps on a
separate Frame. After `md.run(frame, 0)`, time `for _ in range(n): md.run(frame, 1)`
or `md.run(frame, n)` with `time.perf_counter()`, including Frame conversion.
Use the same interior tags for LJ. For both systems use the 240 K velocity recipe below with the corresponding atom count.

For dimers, pair consecutive rows of a 25 × 40 × 50 lattice (z fastest, LJ
spacing, cubic box 50 spacings wide). Set each initial bond to 3.45 Å along z
and use only harmonic bonds with K = 0.1 eV/Å² and r₀ = 3.4 Å. Use the same
mass, timestep and hill parameters as above with one `Metadynamics1D` on
each of the first 32 bond distances. Both schedules gave 249 hills per bias
and identical final CVs, bias energies, total energy, positions, velocities and forces.

For a warm history in Python, use the same 37³ liquid and bias parameters with
240 K velocities from NumPy `default_rng(20261029).normal(size=(50653, 3))` and remove the mean.
Fit the 2,000 tags nearest the box center, breaking ties by lattice index in C order.
Run `md.run(frame, 1001)` untimed to deposit 500 hills, then time `md.run(frame, 100)`
through hill 550 with profiling off. On one AMD EPYC 9655 thread the 50,653-atom run
took 0.484233 s at best in three warm trials (0.470724 s over five).
The closed-form dilation and Gaussian reference checks accuracy only.

For 50,653 atoms on AMD EPYC 9655, run
`mpiexec -n 2 atv_perf run --case md.brownian-lj-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 1 --artifacts DIR`.
Use the exported state in LAMMPS 22 Jul 2025 Update 4 with `processors 2 1 1`,
`fix bd all brownian 1.25 271828 gamma_t 10 rng gaussian` and `thermo 1`.
With one thread per rank, the best of five alternating trials after 100 warm-up
steps took 0.493985 s versus 1.18054 s for `run 100 pre no post no`.
After separate ten-step warm-ups, starting each trial from the exported state,
Python `sim.run(frame, 100)` took 0.497696 s versus 1.06051 s for `run 100`.

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `md.agni-cpu` | `md/agni_cpu.cpp` | MOLPY, POTENTIALS, NEIGHBOR, EVALUATE | `periodic` | One liquid Al evaluation. Pass `--param model=Al_Batra_2019.agni --param input=liquid.data` (molecular data file, metal). For another snapshot set `--param fx=VALUE` to the first input atom’s reference x force in eV/Å. |
| `md.metad-multi-cpu` | `md/metad_multi_cpu.cpp` | PATH, MD, POTENTIALS, NEIGHBOR, FP64 | `metadynamics`, `two-distances` | Time Verlet with joint metadynamics from empty history, excluding setup. Check finite energies and 49 hills after 100 steps or 500 after 1,001 steps, respectively. |
| `md.opes-1d-cpu` | `md/opes_1d_cpu.cpp` | PATH, MD, POTENTIALS, NEIGHBOR, FP64 | `opes` | Time Verlet with fixed-width distance OPES from empty history, excluding setup. Check 49 kernels after 100 steps, positive normalization and finite energy. |
| `md.rmsd-metadynamics-cpu` | `md/rmsd_metadynamics_cpu.cpp` | PATH, MD, POTENTIALS, NEIGHBOR, FP64 | `rmsd`, `short-blocks` | Wall time for `--steps` (100) velocity Verlet steps of a metal-unit LJ liquid with well-tempered RMSD metadynamics on the tagged interior, `--size`³ atoms (37). Run the full interval once (default) or one step per call. Each sample starts with the same coordinates and empty history. Setup is untimed. |
| `md.pair-table-spline-cpu` | `md/pair_table_spline_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, EVALUATE | `periodic` | One warm Evaluate call on a binary liquid of `--size`³ atoms (37), 0.0177 atoms/Å³, 0.3 Å skin. Checks net force and pair energy. Artifact `snapshot.csv`. |
| `md.three-body-table-cpu` | `md/three_body_table_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, EVALUATE | `periodic` | Warm Evaluate on a binary liquid of `--size`³ atoms (37), 0.0177 atoms/Å³, 5.5 Å cutoff and 0.3 Å skin. Checks net force and pair energy. Artifact `snapshot.csv`. |
| `md.sw-cpu` | `md/sw_cpu.cpp` | MOLPY, POTENTIALS, NEIGHBOR, EVALUATE | `periodic` | One warm Si evaluation at 0.055 atoms/Å³ with a 0.3 Å skin, `--size`³ atoms (37). Checks net force. |
| `md.berendsen-cpu` | `md/berendsen_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, FP64 | `lj` | Velocity Verlet with Berendsen coupling at density 0.8, `--size`³ atoms (36), `--steps` (100). Checks kinetic energy and reports bath work. |
| `md.temp-rescale-cpu` | `md/temp_rescale_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, FP64 | `lj` | Whole Verlet loop with temperature correction every ten steps at density 0.8, `--size`³ atoms (36), `--steps` (100). Checks kinetic energy against the final velocities. |
| `md.brownian-lj-cpu` | `md/lj_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, EVALUATE | `lj` | Brownian motion in a distorted simple cubic lattice at density 0.8. Side 37, 100 steps, shifted LJ cutoff 2.5, skin 0.3, D = 0.125, T = 1.25, dt = 0.0001. Checks the global atom count, finite positive total squared displacement using unwrapped positions, and unchanged velocities by tag across all ranks. Run under MPI with `--artifacts DIR` for the initial data and per-rank owner snapshots. |
| `md.lj-cpu` | `md/lj_cpu.cpp` | MD, POTENTIALS, NEIGHBOR, EVALUATE | `lj eam sw-lj` (`eam`, `sw-lj` need MOLPY) | `--steps` (100) CPU MD steps; `--size` is the lattice side (6). LJ fcc (reduced units in metal), EAM Cu Sutton–Chen, SW+LJ Si. `--param tilt=XY,XZ,YZ` (triclinic), `nested=1` (inside an outer Driver). Runs under MPI. Checks (one rank): NVE energy change, final energy and forces against a fresh `cpu::Evaluate`, initial forces against a direct image sum (lj). Artifacts `data`, `eam`, `sw`, `initial.rank<r>.csv`, `final.rank<r>.csv`. |
| `md.nacl-ewald-cpu` | `md/nacl_ewald.cpp` | as above | `liquid|fluid-paper|accuracy`, `liquid-paper|accuracy-config` | `--steps` (200) steps of 512-ion molten NaCl (Petravic & Delhommelle 2003): `PairBorn` (Tosi–Fumi) + `CoulLong` + `KSpaceEwald`, `GearPC` with the Gauss isokinetic or configurational thermostat. With `--timing scopes` the per-component ms/step are metrics. Checks: the initial lattice's Coulomb energy against the NaCl Madelung constant; kinetic energy held (Gauss). Artifacts `data`, `lammps`. |
| `md.lj-cluster-cuda` | `md/lj_cuda.cu` | CUDA, MD, POTENTIALS, NEIGHBOR, EVALUATE | `lj-nve` | `--steps` (100) single-GPU LJ NVE steps on the cluster/tile engine, reduced units, ρ = 0.8, `--size`³ atoms (22). Checks: initial energy against `cpu::Evaluate`, NVE energy change. |
| `md.multi-gpu-force-cuda` | `md/multi_gpu.cu` | as above | `lj-bonded` | `--steps` (100) iterations of forward halo + combined LJ/bonded forces (`MultiGpu`) on a bonded 4³ grid; `--param gpus=N` (2; fewer visible GPUs is a usage error). Check: gathered forces against `cpu::Evaluate`. |
| `md.multi-gpu-nve-cuda` | `md/multi_gpu_md.cu` | as above | `drifting-chains` | `--steps` (200) `run_nve_pe` steps of a bonded LJ lattice (`--size`³, 32) drifting across the subdomain split, so every reneighbor migrates atoms; `--param reneigh=K` (10), `gpus=N` (2; fewer visible GPUs is a usage error). The sample's step loop is the `multi_gpu/run` NVTX range, the window of the iron-law-10 nsys check. Check: atoms conserved. |
| `md.gaff-pme-cuda` | `md/gaff.cu` | CUDA, MD, POTENTIALS, NEIGHBOR, KSPACE, EVALUATE | `all nonbonded bond angle dihedral` (force terms) | `--steps` (100) GAFF + PME NVE steps on a prepared input: `--param input=PATH` (`md/gaff_fragment.input`, the two-chain fragment), `drift_every=K` / `drift_steps=N` (an untimed NVE energy series), `twin=0` (skip the CPU twin). Checks: initial energy and forces against `cpu::Evaluate`, the OpenMM values in `md/gaff_fragment.reference.txt` (default input, `all`), NVE energy change. Artifacts `forces`, `final`, `drift`. |
| `md.residency-cuda` | `md/residency.cu` | CUDA, MD, KSPACE, EVALUATE, MINIMIZER | `lj-nve` … `ethane-rattle` (11) | `--steps` (400) steady CUDA MD steps of a `--size`³ (16) melting liquid; checks: initial energy against `cpu::Evaluate`, NVE drift for `lj-nve`; artifact `final_state` (hex floats) |
| `minimize.lbfgs-cuda` | `md/residency.cu` | as above | `lbfgs`, `lbfgs-ls` | CUDA L-BFGS: a 200+`--steps` iteration run minus a 200 iteration run. Checks: the committed energy against `cpu::Evaluate` at the final positions, energy decrease, largest force below half its start. |

`md/mps_pack.sh OUT BUILD_DIR...` measures MPS packing throughput: K = 1, 2,
4 and 8 concurrent `atv_perf run --case md.residency-cuda` processes on one GPU,
for every listed build tree. `md/residency/compare.py A B` compares two
`final_state` artifacts bitwise, for example from a build before and after a
change.

For `md.agni-cpu`, prepare 37³ Al atoms (26.9815385 u) on a half-offset
simple cubic lattice at 2.37 g/cm³, periodic, in tag order. Use metal units,
Lennard–Jones (0.075 eV, 2.5 Å, cutoff 6.25 Å), uniform velocities at
1200 K (seed 13579), then 1500 NVT steps at 1200 K (2 fs, damping 50 fs).
Write the molecular data file without coefficients. With the files above,
run `atv_perf run --case md.agni-cpu --threads 1 --repeats 1` in alternation
with LAMMPS 22 Jul 2025 Update 4, `pair_style agni`, `run 0 post no` (one
rank and thread, sorting off, 8 Å cutoff, 0.3 Å skin). Best of five warm
samples on AMD EPYC 9655 for 50,653 atoms was 3.970 s native and 6.076 s
for LAMMPS. Python Evaluate took 4.035 s on the same input.

### minimize

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `minimize.distance-cpu` | `minimize/minimize_cpu.cpp` | MINIMIZER, POTENTIALS, NEIGHBOR, EVALUATE | `lj`, `tree` | Projected descent for `--steps` (10) on a perturbed FCC cell of side `--size` (23), density 0.8, two constrained dimers per cell or chains along z. Checks length residual and fresh Evaluate energy. |
| `minimize.distance-cuda` | `minimize/distance_cuda.cu` | CUDA, MINIMIZER, POTENTIALS, NEIGHBOR, EVALUATE, FP64 | `lj`, `tree` | Same periodic inputs, iteration budgets and checks as `minimize.distance-cpu`. |
| `minimize.lbfgs-cpu` | `minimize/minimize_cpu.cpp` | MINIMIZER, POTENTIALS, NEIGHBOR, EVALUATE | `lbfgs`, `lbfgs-ls` | CPU counterpart of `minimize.lbfgs-cuda`. Use `--size 37` for 50,653 atoms. Both use the same displaced LJ lattice, metal skin, 8.5 Å cutoff, history 5, 0.1 Å displacement cap and 200 + `--steps` minus 200 moves. Counts cover the last long run, including setup and trials. Fixed steps start at 0.01. Armijo starts at 1 on both. Compare costs per completed move and report force evaluations separately. |
| `minimize.optimizers-cpu` | `minimize/minimize_cpu.cpp` | MINIMIZER, POTENTIALS, NEIGHBOR, EVALUATE | `lj|rosen-lbfgs|cg|fire` | `--steps` iterations (lj 20, rosen 200) of CPU `Minimize` from a fresh Frame and driver, built before the sample. `rosen`: chained Rosenbrock with an O(N) force, `--size` atoms (1000), so the time is optimizer and driver overhead; `lj`: perturbed fcc crystal, `--size` is the side (4). The criterion never converges; a run that stops early is an error. Metrics: force-phase launches, µs per force call. Checks: final energy against the analytic function or a fresh `cpu::Evaluate`, energy decrease, and an untimed run to convergence against the exact minimum (Rosenbrock: Newton on the analytic Hessian; lj: the fcc lattice sum). |
| `minimize.optimizers-cpu` | `minimize/fixed_axes.h` | MINIMIZER, POTENTIALS, NEIGHBOR, EVALUATE | `fixed-axes-sd` | Relax a periodic harmonic ring with z locked by tag. Use `--size` sites (50000, multiple of eight), LJ units, unit mass, zero rest length, K = 0.5 and steepest descent with alpha = 0.25. The budget is 1000 steps. Check the preserved transverse mean, exact z coordinates, alternating forces and energy 17N/32. |

### observe

`atv_perf run --case observe.widom-mixture-cpu --threads 1 --warmup 1 --repeats 5 --json -`
requires MC and NEIGHBOR. The case inserts probe 9 at 10,000 seeded sites
(seed 1, T = 1.25) in 23³ displaced FCC cells (48,668 hosts, density 0.8).
Types 0 and 3 alternate with (ε, σ) of (0.5, 0.75) and (1, 0.875).
Both native and Python `sample(host)` include neighbor setup (cutoff 2.5,
skin 0.3). Python also materializes the Frame. Widom’s 1963 closed form
provides the reference without an executable timing.

### sampling

`atv_perf run --case sampling.interphase-rotation-cpu --threads 1 --warmup 1 --repeats 5 --json -`
times 200 NVT trials per sample on 50,000 beads between two frozen slabs (3,125
loops and 3,125 ties, density 0.8). Use harmonic bonds ($K=0.75$, $r_0=1$),
shifted LJ ($ε=1$, $σ=0.8$, cutoff 2.5, skin 0.3), $T=1$, seed 191 and
`max_angle=0.35` radians. With the [same coordinates](sampling/interphase_rotation_cpu.cpp)
and one warm-up `mc.run(frame, 200)`, repeat the same Python call five
times, measuring each call with `time.perf_counter()`.
The native checks require both loops and ties to move after warm-up.
The `trials` and `proposals` metrics count timed attempts and displacement
proposals separately. In Python, take the changes in `mc.attempts()` and
`mc.attempts("displace")`. Failed closures consume a trial without a proposal.
Both runs produced 1,000 proposals in 1,000 timed trials.
On an AMD EPYC 9655 with one active thread (one-minute load 140–208),
the best samples took 7.747734 s native and 7.459017 s in Python.
The closed-form constrained measure has no executable timing.

### path

`path.neb-evaluators-python-cpu` (PATH, PYTHON, FP64) embeds the configured
Python interpreter. Make the matching Atomiverse extension and molpy importable
in that environment. Each sample calls `NEB.run` with 17 prebuilt images and
two Python callbacks for the local quartic and harmonic coupling to the mean.
The case checks convergence and a barrier of 1 eV per site.

```sh
atv_perf run --case path.neb-evaluators-python-cpu --size 256 --steps 500 --threads 1 --warmup 1 --repeats 5 --json -
```

`atv_perf run --case path.dimer-cpu --threads 1 --warmup 1 --repeats 5`
requires PATH and FP64. Each sample times one Dimer search on a coupled
quadratic with one unstable mode. The case checks convergence, zero energy
and the full force norm at the saddle. Use `--size 256` for a quick check
of the same problem. The timing default is 12,544 sites.

`path.neb-initial-band-cpu` (PATH, CLASS2) times a prescribed band of quartic
dimers. The default `class2` variant checks the energy and projected force of
five images after one evaluation. Its `--size` is the side of a cube of dimers
(29). The `relax` variant takes the dimer count directly, divides each segment
into four and checks the iteration count and peak energy at evaluation 20.

```sh
atv_perf run --case path.neb-initial-band-cpu --variant relax --size 25000 --steps 20 --threads 1 --warmup 1 --repeats 5 --json -
```

### path

| Case | Source | Gate | Variants | One sample and checks |
| --- | --- | --- | --- | --- |
| `path.dimer-fixed-axes-cpu` | `path/dimer_cpu.cpp` | PATH, FP64 | `quadratic` | One converged saddle search with one free stretch per four sites. `--size` counts sites (65,536 by default, multiple of four). Use `--size 1024` for a quick check. Checks fixed coordinates, free force norm and reaction forces. |

### sampling

`atv_perf run --case sampling.mixture-gcmc-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5`
times guest exchange on a periodic cubic lattice of 50,653 atoms at density 0.8.
Every fifth site starting at zero is a guest. Shifted LJ uses host and guest
(ε, σ) of (1, 1.1) and (0.25, 0.9), cutoff 2.5, skin 0.3, T = m = 1,
z = 0.16 and seed 29. On an AMD EPYC 9655, one thread, the best 100 trials
took 2.158 s natively and 2.024 s for Python `chain.run(frame, 100)` timed
with `perf_counter` on the same schedule. Both runs continued the chain
through five samples after 100 warm-up trials.
The reference is the closed form in Frenkel & Smit (2002), §5.6.1.

### scf

For 14 waters 4 Å apart (42 atoms, 98 STO-3G AOs), run
`atv_perf run --case scf.mp4-cpu --size 14 --threads 1 --warmup 0 --repeats 1 --json -`.
Alternate fresh RHF plus MP4(SDTQ) calls with PySCF 2.15.1, discarding the first
round. Use hcore, DIIS(8, 1), no damping, at most 200 cycles, energy 1e-12 Ha
and residual 1e-8. The reference contracts RCCSD updates at ±MP2 doubles with
zero singles and the leading triples moment. On one AMD EPYC 9655 thread,
the best of five native calls took 42.2549 s versus 49.3129 s for PySCF.
A separate run selected the least busy physical core over the preceding
second before each call. The best of five calls to
`atv.scf.MP4(rhf).calc_energy(frame)` took 39.3686 s versus 43.2937 s for PySCF.

[`scf/calls_cpu.cpp`](scf/calls_cpu.cpp) holds one complete CPU call per row: SCF options,
functionals, correlated ground states, excited states, charges and solvent. Each
sample starts from a fresh Frame and method. `--size` normally counts waters.
For `scf.td-amplitudes-cpu`, it counts fused rings (Cartesian 6-31G*, three
singlet TDHF roots, including the spin-block metric check). The metric
`value` is the number to compare with another program. Check: the same number after
x, y and z are exchanged.

For 11 waters 4 Å apart (33 atoms, 330 spherical AOs), alternate
`atv_perf run --case scf.rks-cpu --variant def2-mtzvp --size 11 --threads 1 --warmup 0 --repeats 1`
with fresh Python RKS calls and PySCF 2.15.1. Use PBE, Hcore, Fine
(level 3 Treutler), 4000 MB, 1e-11 Ha and 1e-8 residual tolerance.
On AMD EPYC 9655 with one thread, the best of five after one warm-up was
23.9446 s native, 23.2309 s via Python and 66.2656 s for PySCF.

For the def2-SVP Hessian norm in eV/Å², run
`atv_perf run --case scf.rhf-hessian-svp-cpu --size 2 --threads 4 --warmup 1 --repeats 1 --json -`
or use `scf.uhf-hessian-svp-cpu` for the OH doublet beside two asymmetric waters.
Alternate five calls with PySCF 2.15.1 using MINAO, damping 0.15, DIIS history 12
from step 1, SCF thresholds 1e-11 and 1e-8, and response tolerance 1e-12.
Time PySCF's Krylov solver on the RHF response vectors,
including residual refinement to the same tolerance. The unrefined UHF result
violated translation invariance by 1.3e-5 Ha/Bohr².
On four AMD EPYC 9655 threads, the best native and PySCF times for RHF
(6 atoms) were 0.63814 s and 2.87867 s at one-minute loads of 147 to 332.

With the same settings and four active threads, five alternating fresh
Python calls to `atv.scf.RHFHessian(ref).run(frame)` and the corresponding
PySCF SCF and Hessian kernels gave best times of 67.9283 s and 72.0926 s
for six waters (18 atoms) at one-minute loads of 121 to 204.

For UHF, set `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
for both programs. Alternate each native case with PySCF 2.15.1 UHF and
Hessian kernels on an AMD EPYC 9655. After one warm-up pair, take the best
of five. Include SCF and refine the PySCF Krylov solution until each coupled
residual norm is at most 1e-12.

- `atv_perf run --case scf.uhf-hessian-svp-cpu --size 2 --warmup 0 --repeats 1 --json -`
  uses the def2-SVP settings above (8 atoms). Refine each right-hand side
  separately because the shared Krylov subspace became singular.
  Atomiverse took 1.10160 s and PySCF 12.6880 s at one-minute loads of 69 to 118.
- `atv_perf run --case scf.uhf-hessian-sto3g-cpu --size 10 --warmup 0 --repeats 1 --json -`
  adds ten waters around OH (32 atoms). Use Cartesian STO-3G, MINAO,
  DIIS history 8 from step 1, zero damping, SCF thresholds of 1e-12 Ha
  and 1e-10, at most 200 cycles and batched response refinement.
  Atomiverse took 9.79288 s and PySCF 70.8029 s at one-minute loads of 104 to 206.

For `scf.gcp`, time Python `Evaluate.run(frame)` with `GCP.Method.HF3c`
and `NeighborList(60, 0.3)` in electron units on an isolated 180 × 180
graphene rhombus (64,800 atoms, C–C 2.683 Bohr). Alternate with simple-dftd3
1.7.0 `dftd3_get_counterpoise` (HF/MINIX, 60 Bohr, energy and gradient).
One AMD EPYC 9655 thread took 0.958521 s and 25.5811 s respectively
(best of three after warm-up, unchanged over five).
Rounding the carbon Slater exponents to single precision in the analytic
2s overlap explains the 8.9853e-6 Ha difference to within 5.4e-9 Ha.

`atv_perf run --case scf.dmet-cpu --size 92 --threads 1 --json scf.dmet-cpu.json`
times one-shot molecular DMET including RHF/STO-3G (energy tolerance 1e-12 Ha,
residual tolerance 1e-9) and the impurity FCI solves. Here `--size` counts hydrogen
atoms (even, 2 to 92) spaced alternately 1.4 and 2.8 bohr apart. Consecutive
triples form fragments, with the last fragment taking any remaining atoms.
Compare the total energy in Hartree with the PySCF calculation using Löwdin
orbitals and the same fragment partition. [Results](../results.csv) lists the
processor, version and best times for both programs.

For `scf.wb97x-cpu`, each call computes analytic forces with grid response on
four waters by default. The RKS calculation uses spherical def2-SVP, the Fine
grid, a MINAO guess, zero damping and convergence thresholds of 1e-11 Ha and
1e-8 for the residual. It checks the net force within 1e-6 eV/Å on each axis
and returns the energy in Ha. For the 14-water comparison, set
`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for both
programs. Run `atv_perf run --case scf.wb97x-cpu --size 14 --warmup 0 --repeats 1`
in alternation with PySCF 2.15.1 using level 3 and full grid response.
After one warm-up round, the best of five on an AMD EPYC 9655 was
16.0255 s for Atomiverse and 107.685 s for PySCF.

The cases below have more variants and pinned references.

The `scf.rks-cpu` case uses PBE with STO-3G by default. Use `--variant def2-msvp --size 32`
for spherical def2-mSVP with a core Hamiltonian guess and a Fine grid.

For `scf.romp2-cpu`, `--size` counts oxygen atoms (default 8) in a neutral doublet
OH·(H₂O)ₙ₋₁ spaced 4 Å along the dipoles. The call returns the STO-3G ROHF plus
semicanonical ROMP2 total energy in Ha and checks both doubles components and singles.

For `scf.romp2-gradient-cpu`, `--size` counts oxygen atoms in the same chain
(default 5). The result is the Euclidean norm of the diagonal ROMP2 forces
in eV/Å. Both signs of every displacement use the central spin densities.

For `scf.td-amplitudes-cpu`, run
`OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 atv_perf run --case scf.td-amplitudes-cpu --size 2 --warmup 0 --repeats 1`.
Use neutral planar naphthalene (18 atoms, C–C 1.40 Å and C–H 1.08 Å), Cartesian 6-31G*,
SCF energy 1e-11 Ha, orbital and response residuals 1e-9, three singlets.
On AMD EPYC 9655, eight threads, best of five alternating calls after warm-up,
native TDHF took 2.5839 s. Python `mf.calc_energy(frame)`, `solve(3)` and reading
`x` and `y` took 2.2116 s for TDHF, 1.9657 s for TDA and 20.4410 s for LSDA TDDFT
(Fine grid). PySCF 2.15.1 `mf.kernel()` and `td.kernel()` with `nstates=3`,
`lindep=1e-22` and level 3 LDA,VWN for TDDFT took 98.5828 s, 12.6892 s and 28.2634 s respectively.

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `scf.rhf-cpu`, `scf.uhf-cpu`, `scf.rohf-cpu`, `scf.ghf-cpu` | `scf/hf_cpu.cpp` | HF | RHF `huckel-631g` and `sap-631g` (all-trans alkane, `--size` carbons, energy 1e-11 Ha, residual 1e-8, PySCF energy checks at `--size 8` and `--size 18` within 1e-8 Ha), `water-sto3g\|def2svp`, `fluoroalkane-sto3g`, `chloroalkane-sto3g`, UHF and ROHF `o2-sto3g\|def2svp`, GHF `h2\|h3-sto3g` or `cfmm-631g` (even `--size` H₃ fragments, default 16, 1.4 Å sides, 40 Å apart, streaming by default, π/3 spin rotation per AO, DIIS 8 from cycle 0, no damping, energy 1e-11 Ha, residual 1e-8). GHF `--timing components` reports the last fresh solve | one complete CPU HF call on a fresh Frame and method; RHF `--size` counts waters or CH₂ units in X–(CH₂)n–X (4). `--param cache_mb` (0 for CFMM, 4000 otherwise, 0 streams J/K), `forces=1`, `mpi=1` (collective J/K under `mpiexec`). Checks: energy and forces against the PySCF 2.15.1 pins in `scf/pyscf_pins.h` at tabulated sizes, including both halogenated chains at `--size 6` and the chlorinated chain at `--size 13`. Artifact `samples.jsonl`. |
| `scf.hf-diis-cpu` | `scf/calls_cpu.cpp` | HF | `default intact plus minus` | RHF/STO-3G, MINAO, eight CDIIS slots from cycle 1. The default checks axis exchange on 16 waters. The other variants report the energy, iterations and commutator norm on 12 waters unless `--size` is given. The signed variants move the second oxygen by ±0.0001 Bohr along z. |
| `scf.hf-guess-cpu` | `scf/hf_guess_cpu.cpp` | HF | `seed-def2svp`, `seed-631gs`, `energy-def2svp`, `energy-631gs` | One fresh RHF density or cold solve on hydrated chloride. `--size` counts waters and `--param guess=minao` or `guess=hcore` selects the start. Seeds check density symmetry. Converged energies must agree within 1e-8 Ha with an untimed fresh solve after cycling the coordinate axes. |
| `scf.uhf-stability-cpu` | `scf/uhf_stability_cpu.cpp` | HF | `polyenyl` | Three lowest orbital curvatures on a converged 6-31G radical with an odd number of carbons (`--size`). The SCF is outside the samples. |
| `scf.ubse-cpu` | `scf/ubse_cpu.cpp` | HF | `full tda` | Fresh UHF, spectral G0W0 and three spin-conserving roots on a chain of `--size` hydrogens (even, default 32), charge +1. |
| `scf.uhf-tda-cpu` | `scf/uhf_tda_cpu.cpp` | HF | `cold h32` | Fresh UHF and all spin-conserving TDA roots with transition properties. |
| `scf.uhf-tda-cuda` | `scf/uhf_tda.cu` | CUDA, HF | `cold h32` | Same spectrum and PySCF checks. |
| `scf.g0w0-linearized-cpu` | `scf/calls_cpu.cpp` | HF | `default` | Fresh RHF (1e−11 Ha energy, 1e−9 gradient) and all direct-RPA modes on `--size` waters (16 by default, 4 Å apart) in Cartesian STO-3G. Checks the spectrum and Z factors, then returns the HOMO–LUMO gap in eV and checks it under axis exchange. |
| `scf.rpa-cpu`, `scf.rpa-cuda` | `scf/rpa_cpu.cpp`, `scf/rpa_cuda.cu` | HF, CUDA for the device case | `warm response` | Cartesian STO-3G chain of `--size` waters (default 4). Use `warm` for RHF plus the full singlet spectrum or `response` to reuse the converged orbitals. Reports orbital counts and RHF iterations. |
| `scf.xdm-cpu`, `scf.xdm-cuda` | `scf/xdm_cpu.cpp` | HF, FP64 | `bj` | One XDM call on a STO-3G chain of `--size` waters with five occupied Löwdin orbitals per water. Supply `--param atoms=PATH`, the free-atom densities (format: `read_atoms` in the source). Reports orbital preparation separately and checks net force. |
| `scf.mp2-cpu` | `scf/mp2_cpu.cpp` | HF | `cold warm` | one complete CPU RHF + canonical MP2 call, STO-3G water chain, `--size` waters (4). Checks: E_tot, E_corr, E_os, E_ss against the PySCF pins (1, 2, 4, 8 waters). |
| `scf.mp2-cuda` | `scf/mp2.cu` | CUDA, HF | `cold warm` | the same call on CUDA; `--param workspace_mb` (4096). Checks: the CPU call and the PySCF pins. Metrics: device free memory before and after (not peaks). |
| `scf.mp4-cpu` | `scf/calls_cpu.cpp` | HF | `default` | Fresh RHF and all-electron MP4(SDTQ) on a STO-3G water chain. `--size` counts waters (8). Checks the energy sum and axis permutation at every size and the 14-water total against PySCF tensor contractions. |
| `scf.tdhf-cuda` | `scf/tdhf.cu` | CUDA, HF | `warm` | Alternate CPU and GPU RHF plus lowest singlet TDHF for a STO-3G chain of `--size` waters (7 by default). Reports response and total seconds separately. |
| `scf.ccsd-cuda` | `scf/ccsd.cu` | CUDA, HF | `diis` | Public RHF + CCSD energy on a STO-3G chain of `--size` waters (4). Checks correlation and total energies against CPU. For a device capacity run use `--size 22 --param twin=0 --warmup 0 --repeats 1` (unverified timing). |

Run the displaced 88-water comparison with
`atv_perf run --case scf.hf-diis-cpu --size 88 --variant plus --threads 1`.
Each solve starts from a fresh Frame and method with a 4000 MB cache, an
energy threshold of 1e-11 Ha and a commutator threshold of 1e-8 Ha.
The energy pin uses PySCF 2.15.1 RHF with EVD for CDIIS and an orbital
gradient threshold of 1e-8 Ha. See the [timings](../results.csv).

For UHF-TDA, omit `--variant` for the water cation (22 roots). Use `h32`
for the 32-hydrogen cation (511 roots, Cartesian STO-3G).

```bash
"$BUILD/bin/atv_perf" run --case scf.uhf-tda-cpu --variant h32 --threads 8 --json -
"$BUILD/bin/atv_perf" run --case scf.uhf-tda-cuda --variant h32 --threads 8 --json -
```

Each sample starts from a fresh Frame and method with a 200-cycle limit.
The last sample supplies the iteration count and spectrum checks. Both
variants check the UHF energy and first excitation. H32⁺ also checks the
highest excitation and total oscillator strength.

### pw

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `pw.si-offsets-cpu` | `pw/pw_cpu.cpp` | PW | `101` `energy-223` | PBE at 26/104 Ry on 1×1×`--size` diamond-Si cells (1). `101` shears x by 0.04 y, displaces the first atom by 0.04 Å along x and times `calc_energy`, `calc_forces` and `calc_stress` on one 2×3×1 SCF. `energy-223` times the undeformed 2×2×3 energy. Both use offsets (1,0,1), check populations and folded counts, and compare with Quantum ESPRESSO at size 3. The skew cell also checks energy, force and shear stress at sizes 4 and 5. |
| `pw.blyp-occupation-stress-cpu` | `pw/blyp_stress_cpu.cpp` | PW | `gaussian` | Fresh BLYP Γ stress on the sheared diamond-Si cube replicated `--size` per axis (1), GTH-PBE-q4, 12/48 Ry, Gaussian width 0.02 Ry, `--param tol` (1e-8). Checks convergence, finite stress and electron count. |
| `pw.berry-cpu` | `pw/berry_cpu.cpp` | PW | `pbe` | `atv_perf run --case pw.berry-cpu --size 2 --threads 1` runs a Γ-point SCF and four eight-link strings along z. Stack one or two eight-atom 3C-SiC cells along z with `--size` (default 2). The first carbon moves by 0.0436 Å along z. Check the total polarization against Quantum ESPRESSO 7.6 modulo 2 e. |
| `pw.dfpt-cpu` | `pw/dfpt.cpp` | PW | `lsda` | Ground state and direct phonons at fractional (0.13, 0.21, 0). Check convergence and Hermiticity before projection. `atv_perf run --case pw.dfpt-cpu --threads 1` uses eight Si atoms, Γ sampling, 16 occupied bands, 10/40 Ry, a 24³ grid and Si_lda_nc.upf. |
| `pw.si-supercell-cpu` | `pw/pw_cpu.cpp` | PW | `lsda` | one plane-wave LSDA SCF `run(frame)` on the 8-atom diamond-Si cube replicated `--size` per axis (1). `--param upf` (`tests/data/pw/Si_lda_nc.upf`), `ecut_ry` (15), `k_mesh` (1), `tol` (1e-6), `max_iter` (100). Check: energy per atom inside the PseudoDojo E_min band. |
| `pw.si-supercell-cuda` | `pw/pw.cu` | CUDA, PW | `lsda` | the same on `cuda::pw::PW`; checks: the band and `cpu::pw::PW` with the same settings. |

For the eight-atom case on one AMD EPYC 9655 core, the best of five alternating samples after warm-up took 10.10 s in the native case, 8.91 s through Python and 16.60 s in Quantum ESPRESSO 7.6 (`pw.x` then `ph.x`, symmetry off). The density and response tolerances were 1e-10 and 1e-8, with CG at 1e-10. The reference used `conv_thr=1e-14`, `diago_thr_init=1e-15` and `tr2_ph=1e-16`.

### gpw

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `gpw.rks-cpu` | `gpw/rks_cpu.cpp` | GPW | `explicit-forces` | Fresh Frame and method for 36 displaced H₂ molecules at Γ, 144 orbitals, 400 Ry. Checks total energy and the first force vector against CP2K 2026.2 with the matching Libxc PBE components (`GGA_X_PBE`, `GGA_C_PBE`). The built-in PBE shorthand gives a small systematic offset that accumulates with cell size. |
| `gpw.water-cpu` | `gpw/gpw_cpu.cpp` | GPW | `energy forces` | one PBE `calc_energy` or `calc_forces` of an isolated water molecule in a 10 Å box at 400 Ry. `--param tol` (1e-7), `max_iter` (100). Checks: energy and forces against CP2K. |
| `gpw.charged-cpu` | `gpw/gpw_cpu.cpp` | GPW | `forces` | Build and compute PBE forces for H₃O⁺ and seven waters in a periodic 6.2 Å cube at 280 Ry on four grids. Checks the energy and every force component against CP2K 2026.2 at Γ. |
| `gpw.si-kpoints-cpu` | `gpw/gpw_cpu.cpp` | GPW | `multigrid single-grid` | one PBE `calc_energy` of the four-atom silicon cell on a 2×2×2 mesh at 150 Ry, on four density grids or one. `--param tol` (1e-8), `max_iter` (60). Check: energy against CP2K with the same number of grids. |
| `gpw.products-cpu` | `gpw/gpw_cpu.cpp` | GPW | `collocate integrate` | `--steps` (200) passes over 36 groups of Gaussian products of s, p and d shells and one 48³ grid, on one thread. Check: the integrals over all space in closed form. |
| `gpw.mp2-cpu` | `gpw/mp2_cpu.cpp` | GPW | `full-mesh` | one `mp2()` call after PBE convergence on six periodic hydrogen dimers, 320 Ry, 6 occupied and 18 virtual orbitals at each of three k points. Checks both spin contributions against PySCF KMP2. |
| `gpw.rpa-cpu` | `gpw/correlation_cpu.cpp` | GPW | `gamma` | one `direct_rpa()` call after PBE convergence on eight periodic hydrogen dimers, 320 Ry, all 192 transitions. Checks the correlation energy against CP2K RI-RPA. |

For 12 H atoms (3 × 2 × 1 dimers, 5 Bohr spacing), alternate
`atv_perf run --case gpw.mp2-cpu --threads 1 --warmup 0 --repeats 1`
with PySCF 2.15.1 `kmp2.kernel(..., with_t2=False)` on one thread.
Use PBE, DZV-GTH-PADE, GTH-PBE-q1, a 90 × 60 × 30 FFT grid, Γ and
±⅓ along the first reciprocal axis, SCF energy and residual tolerances
of 1e-10 and no exchange-divergence correction. After a warm-up pair,
the best of five pairs on AMD EPYC 9655 took 9.05177 s for Atomiverse
and 48.3078 s for PySCF, excluding SCF.

For the 16-atom row in [results.csv](../results.csv), run
`OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 atv_perf run --case gpw.rpa-cpu --warmup 0 --repeats 1`
once to warm up and five more times, alternating with `mpiexec -n 16 cp2k.psmp -i timed.inp`
using one thread per rank. Compare the call with the maximum total time of `mp2_main`
for the same 80³ grid, DZV-GTH-PADE, GTH-PBE-q1 and 32-point RI-RPA with RI_63.
Omit the suite command's `--threads 16` when reproducing this row. It overrides
both environment variables and gives OpenBLAS 16 threads instead of one.
On an AMD EPYC 9655 the best times were 1.86773 s and 42.855 s (CP2K 2026.2).

For five periodic waters (5 × 1 × 1, 8 Bohr spacing, PBE, 400 Ry, 20 occupied
and 20 virtual orbitals), Python `build(frame)`, `calc_energy(frame)` and
`direct_rpa()` together took 5.63048 s on the same processor and thread settings.
CP2K 2026.2 took 77.8367 s with `mpiexec -n 16 cp2k.psmp -i matched.inp`
(one thread per rank, O SZV and H DZV GTH-PADE, GTH-PBE, RI_154 and RI_63,
32 quadrature points, SCF tolerance 1e-11). Both times are best of five after warm-up.

### semiempirical

Every semiempirical case requires `--threads 1` (one OpenMP and BLAS
thread).

| Case | Source | Gate | Variants | One sample; checks |
| --- | --- | --- | --- | --- |
| `semiempirical.gfn0-fermi-cpu` | `semiempirical/gfn0_fermi_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | Free energy and analytic forces at 4000 K. Check the electron count and the free energy at 448 double bonds. |
| `semiempirical.gfn1-cpu` | `semiempirical/gfn1_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `formamide polyene` | SCC and analytic forces. The suite uses 88 formamide molecules on both backends. |
| `semiempirical.gfn1-alpb-cpu` | `semiempirical/gfn1_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `peptide` | Aqueous polyglycine forces. `--size` counts residues. Check the SCC residual, total energy and solvent contribution. |
| `semiempirical.gfn1-br-i-cpu` | `semiempirical/gfn1_br_i_cpu.cpp` | SEMIEMPIRICAL, FP64 | `bromoiodomethane` | Vacuum GFN1 forces at 300 K. `--size` counts CH₂BrI molecules. |
| `semiempirical.gfn1-gbsa-cpu` | `semiempirical/gfn1_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `peptide` | Aqueous GBSA forces on polyglycine. `--size` counts residues. Check the shell residual, total energy and solvent contribution. |
| `semiempirical.gfn1-orbitals-cpu` | `semiempirical/gfn1_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `polyene` | SCC and analytic forces. `--size` counts double bonds. Check the level count, shell residual and frontier gap. |
| `semiempirical.gfn1-wiberg-cpu` | `semiempirical/gfn1_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `polyene` | Energy and Wiberg bond orders at 300 K. `--size` counts double bonds. Check the shell residual and terminal C=C order. |
| `semiempirical.gfn1-wiberg-cuda` | `semiempirical/gfn1_cuda.cu` | CUDA, SEMIEMPIRICAL, EVALUATE, FP64 | `polyene` | Energy and Wiberg bond orders on the same chain at 300 K. |
| `semiempirical.gfn2-alpb-cpu` | `semiempirical/gfn2_alpb_cpu.cpp` | SEMIEMPIRICAL, EVALUATE, FP64 | `peptide` | Aqueous polyglycine forces. `--size` counts residues. Check the SCC residual, total energy and solvent contribution. |
| `semiempirical.gfn2-matrices-cpu` | `semiempirical/gfn2_matrices_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | GFN2 energy and both AO matrices at 0 K. Check the SCC residual and electron count from the density and overlap. |
| `semiempirical.gfn2-orbitals-cpu` | `semiempirical/gfn2_orbitals_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | GFN2 energy and orbital spectrum at 0 K. Check the orbital and electron counts, SCC residual and frontier gap. |
| `semiempirical.gfn2-fermi-cpu` | `semiempirical/gfn2_fermi_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | GFN2 free energy and analytic forces at 10000 K. Check the electron count, SCC residual and free energy at 224 double bonds. |
| `semiempirical.gfn2-spinp-fermi-cpu` | `semiempirical/gfn2_fermi_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | Doublet radical cation forces at 10000 K with full spin polarization. Check the spin and electron counts and SCC residual. |
| `semiempirical.gfn2-spin-fermi-cpu` | `semiempirical/gfn2_fermi_cpu.cpp` | SEMIEMPIRICAL, FP64 | `polyene` | Radical cation forces at 10000 K. Check the spin and electron counts and SCC residual. |
| `semiempirical.nddo-forces-cold-cuda` | `semiempirical/nddo_forces.cu` | CUDA, SEMIEMPIRICAL, EVALUATE, FP64 | `am1 rm1 mndo pm3` | fresh CUDA method, `forces()`; CPU twin, monomer OpenMOPAC pins |
| `semiempirical.nddo-forces-resident-cuda` | `semiempirical/nddo_forces.cu` | as above | `<method>-fixed|moving` | `--steps` (20) resident Evaluate steps; CPU twin at the final geometry |
| `semiempirical.nddo-energy-cold-cuda` | `semiempirical/nddo_energy.cu` | as above | `am1 rm1` | fresh CUDA method, `run()` (energy, charges); CPU twin, net charge, monomer pins |
| `semiempirical.nddo-energy-warm-cuda` | `semiempirical/nddo_energy.cu` | as above | `am1 rm1` | `--steps` (20) `run()` calls on one CUDA method; same checks |
| `semiempirical.nddo-energy-resident-cuda` | `semiempirical/nddo_energy.cu` | as above | `am1 rm1` | `--steps` (20) resident Evaluate steps requesting energy only; same checks |
| `semiempirical.dftb0-3ob-cpu` | `semiempirical/dftb0_3ob_cpu.cpp` | SEMIEMPIRICAL | `urea` | Non-SCC molecular 3ob-3-1 forces and net charge check. `--size` counts molecules in a finite cut of a tetragonal crystal. |
| `semiempirical.dftb0-charge-cpu` | `semiempirical/dftb0_charge_cpu.cpp` | SEMIEMPIRICAL | `acetate` | Molecular mio-1-1 acetate forces and net charge check. `--size` counts water molecules. |
| `semiempirical.dftb0-periodic-cpu` | `semiempirical/dftb0_periodic_cpu.cpp` | SEMIEMPIRICAL | `forces diamond` | Neutral mio-1-1 forces and net charge check. Default `forces` uses `--size` waters (128) on a 3×1×1 mesh. For `--variant diamond --size 4`, the size is the number of conventional cells per axis and must divide 8. The mesh has 8/size points per axis before time-reversal folding. |
| `semiempirical.dftb3-charge-cpu` | `semiempirical/dftb3_charge_cpu.cpp` | SEMIEMPIRICAL | `acetate` | Molecular 3ob-3-1 acetate forces, residual and net charge. `--size` counts waters in alternating layers. |
| `semiempirical.dftb3-fermi-cpu` | `semiempirical/dftb3_fermi_cpu.cpp` | SEMIEMPIRICAL FP64 | `polyene` | Molecular 3ob forces and Mermin free energy at 3000 K. `--size` counts double bonds in an all-trans chain. |
| `semiempirical.dftb3-spin-fermi-cpu` | `semiempirical/dftb3_spin_fermi_cpu.cpp` | SEMIEMPIRICAL FP64 | `evaluate` | Molecular 3ob doublet forces and fixed spin counts at 10000 K. `--size` counts amide units in a radical chain. |
| `semiempirical.nddo-forces-cold-cpu` | `semiempirical/nddo_forces_cpu.cpp` | SEMIEMPIRICAL | `am1 rm1 mndo pm3` | fresh CPU method, `forces()`; net force, finite-difference force, monomer pins |
| `semiempirical.nddo-forces-warm-cpu` | `semiempirical/nddo_forces_cpu.cpp` | SEMIEMPIRICAL | `<method>-fixed|moving` | `--steps` (20) calls on one CPU method; cold restart at the final geometry |
| `semiempirical.nddo-energy-cold-cpu` | `semiempirical/nddo_energy_cpu.cpp` | SEMIEMPIRICAL | `am1 rm1` | fresh CPU method, `run()`; net charge, monomer pins |
| `semiempirical.nddo-energy-warm-cpu` | `semiempirical/nddo_energy_cpu.cpp` | SEMIEMPIRICAL | `am1 rm1` | `--steps` (20) `run()` calls on one CPU method; cold restart, net charge, monomer pins |

For GFN0, `--size 448` gives neutral all-trans C896H898 (1794 atoms).
After trials at 128, 256 and 384 double bonds, 448 fit both the 4 GiB
memory budget and the 120 s limit per call. On one AMD EPYC 9754 thread,
warm up each program once and alternate five pairs. The best time for
`atv.semiempirical.GFN0(electronic_temperature=4000)` calling
`calc_forces(frame)` was 42.8712 s. For xtb 6.8.0 with
`xtb chain.xyz --gfn 0 --etemp 4000 --acc 1 --grad --norestart --json`
it was 69.1857 s. GFN0 has no SCC iterations. Both used one active thread,
verified by per-thread CPU times. Each pair checked free energy, occupations,
EEQ charges and all Cartesian forces.

For GFN2 at 10000 K, scale the same all-trans chain from 64 and 128 to
224 double bonds (C448H450, 898 atoms, 2242 orbitals). At that size the
xtb warm-up took 116.89 s of the 120 s budget. On an AMD EPYC 9754, warm
up once and alternate five pairs. The best Python `calc_forces(frame)`
time with `atv.semiempirical.GFN2(electronic_temperature=10000)` was
58.2451 s. The best time for xtb 6.8.0 was 89.0490 s (1.53× speedup)
with `xtb chain.xyz --gfn 2 --grad --etemp 10000 --acc 0.0005 --iterations 250 --norestart --parallel 1 --json`.
Both used one active thread, verified by per-thread CPU times. Set
`set_max_iter(250)` and `set_convergence(1e-8)` for the maximum shell and
multipole residual. The xtb thresholds were 1e-8 e and 5e-10 Eh.
Each pair checked free energy, the entropy term from the occupations,
orbital occupations, Mulliken charges and every force component.

For the GFN2 doublet radical cation at 10000 K, use the same chain and
SCC settings with `charge=1, multiplicity=2` and add `--chrg 1 --uhf 1`
to the xtb command above. After trials at 64 and 128 double bonds, xtb
reached the 120 s limit at 240. Both programs completed all calls at
224 double bonds (C448H450⁺, 898 atoms, 2242 orbitals). On an AMD EPYC
9754, one warm-up each and five alternating pairs gave best times of
61.3231 s for Python `calc_forces(frame)` and 92.5871 s for xtb 6.8.0
(1.51×). Per-thread CPU times confirmed one active thread each. The
one-minute load was 54.56 at the start and 24.43 at the end. Each pair
checked free energy, charges, all signed forces, occupations and the
entropy term. For the two spin populations, solve for separate chemical
potentials on the xtb JSON spectrum at 1121 alpha and 1120 beta electrons
and check their sum against the reported occupations.

For the GFN2 spectrum at 0 K, use neutral all-trans C544H546
(`--size 272`, 1090 atoms, 2722 levels). This was the largest chain tested
within 120 s per call. At 288 and 304 double bonds xtb exceeded that limit.
On an AMD EPYC 9754, warm up each program once and alternate five pairs.
The best Python time was 46.0116 s for `GFN2.calc_energy(frame)` followed
by `last_orbital_energies()`, `last_occupations()` and `last_homo_lumo_gap()`.
The best xtb 6.8.0 time was 81.5333 s (1.77 times as fast for Atomiverse)
with `xtb chain.xyz --gfn 2 --chrg 0 --uhf 0 --etemp 0 --acc 0.0005 --iterations 250 --norestart --parallel 1 --json`.
Use `set_convergence(1e-8)` and `set_max_iter(250)` for Atomiverse.
The xtb thresholds were 1e-8 e and 5e-10 Eh. Per-thread CPU times showed
one active thread each. CPU time divided by wall time was 99.9% to 100%
for Python and 96.5% to 97.7% for xtb. Each pair checked the energy,
charges, occupations, ordered levels and gap. Occupations matched exactly.
The largest level and gap differences were 4.07e-8 eV and 1.82e-9 eV.

For all-trans C560H562 (1122 atoms, 3364 spatial levels), alternate
`atv_perf run --case semiempirical.gfn1-orbitals-cpu --variant polyene --size 280 --threads 1 --warmup 0 --repeats 1`
with `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --etemp 300 --acc 0.0001 --iterations 500 --norestart --grad --json`.
The maximum shell residual target is 2e-9 e. On AMD EPYC 9655 with one thread each,
the best of five after warm-up was 68.8326 s for Atomiverse and 72.4271 s for xtb 6.8.0.

For Wiberg bond orders, use the neutral all-trans C440H442 chain in
`semiempirical.gfn1-wiberg-cpu` (`--variant polyene --size 220 --threads 1`).
Time Python `GFN1.calc_energy(frame)` followed by `last_bond_orders()` at
300 K with a 2e-9 e shell tolerance and a limit of 500 iterations. Alternate with
`xtb mol.xyz --gfn 1 --wbo --etemp 300 --acc 0.0001 --iterations 500 --chrg 0 --uhf 0 --norestart --parallel 1 --json`.
On an AMD EPYC 9754 the best of five pairs after warm-up took 40.4249 s for
Atomiverse and 57.3215 s for xtb 6.8.0 (1.42 times as fast). CPU time divided
by wall time was 0.9998 to 0.9999 for Python and 0.9972 to 0.9984 for xtb,
with one active thread each. Every pair checked energy, charges, occupations
and all 883 reported bond orders. The largest bond order error was 2.85e-10.

For the full matrix, a separate comparison on the same AMD EPYC 9754 and chain
used the Python GFN1-xTB calculator in tblite 0.8.0 with accuracy 0.0001,
300 K and up to 500 iterations. The best of two alternating pairs after
warm-up took 62.1394 s for Atomiverse and 103.9610 s for tblite (1.67 times
as fast). Each used one active thread with CPU time above 99.8% of wall time.
All 777924 matrix entries agreed within 2.66e-10.

On an AMD EPYC 9655 and a GeForce RTX 5090, repeat the same C440H442
calculation in the order CPU, CUDA, xtb 6.8.0 and tblite 0.8.0, with one
CPU thread each. Keep the requested shell tolerance at 2e-9 e. To resolve
small Wiberg orders, both Atomiverse backends also require a residual
below 1e-11 e. The best wall times of two rounds after one warm-up were
21.310 s, 8.004 s, 26.518 s and 33.996 s, respectively. CUDA was 2.66
times as fast as CPU. The largest CUDA difference from the CPU matrix was
8.53e-14. The CPU differences were at most 2.90e-10 for the 883 entries
printed by xtb and 2.70e-10 for the full tblite matrix.

The extra density accuracy raised the SCC count from 15 to 20 on CPU
and from 18 to 23 on CUDA. Earlier timings at the requested tolerance
alone were 16.103 s and 7.510 s, respectively. Before the density response
and Cholesky transformation, CUDA took 22.153 s with one overlap
diagonalization and 16 full orbital solves.

Trace the full Python CUDA call with CUDA graph nodes in Nsight Systems.
The 23 SCC steps comprised 4 full orbital solves (`occupations`) and
19 predictions (`response_matrix`). Kernels occupied 98.79% of the interval
from the first kernel start to the last kernel end. Jacobi diagonalization
took 6.543 s, the final density-overlap product took 22.270 ms and the
Wiberg reduction took 0.056 ms. From the first Jacobi solve to the last
convergence decision, the trace recorded four device-to-device copies
and no host transfers or synchronization events.

For neutral H-(Gly)120-OH (843 atoms), use the geometry in
`polyglycine_geometry.h` and the 1 M gas and solution standard state.
Alternate Python `GFN1.calc_forces(frame)` with
`xtb mol.xyz --gfn 1 --alpb water --grad --etemp 300 --acc 0.0001 --iterations 500 --norestart`.
Set `ALPB("water")`, 300 K, a maximum shell residual of 2e-9 e and 500 iterations.
Check the total and solvent energies, Mulliken charges and all force components
in each pair. On an AMD EPYC 9754, the best of five pairs after one warm-up
was 52.1383 s for Atomiverse and 60.5533 s for xtb 6.8.0 (1.16 times as fast).
CPU time divided by wall time was 0.999 to 1.000 for Python and 0.997 to
0.999 for xtb 6.8.0, consistent with one active thread each.

For GFN1 GBSA, use H-(Gly)144-OH (1011 atoms) and `GBSA("water")`.
Set 300 K, a maximum shell residual of 2e-9 e and 500 iterations.
Alternate Python `GFN1.calc_forces(frame)` with
`xtb input.xyz --gfn 1 --gbsa water --grad --chrg 0 --acc 0.0001 --etemp 300 --iterations 500 --norestart`.
On an AMD EPYC 9754, the best of five pairs after one warm-up per program
was 87.9498 s for Atomiverse and 100.9764 s for xtb 6.8.0 (1.15 times as fast).
Both used one active thread. CPU time divided by wall time ranged from
0.999908 to 0.999910 for Python and 0.9865 to 0.9985 for xtb 6.8.0.
Every pair agreed within 1.76e-8 eV for both total and solvent energies,
5.39e-9 e for Mulliken charges and 2.00e-8 eV/Å for every force component.
In separate trials, xtb 6.8.0 reached the 120 s limit at 156 residues
and one Atomiverse warm-up at 144 residues took 143.76 s.

For GFN2 ALPB, use the same neutral chain geometry and 1 M gas and
solution standard state. Set `ALPB("water")`, 0 K, a maximum shell and
multipole residual of 2e-9 in atomic units and 500 iterations. Alternate
Python `GFN2.calc_forces(frame)` with
`xtb mol.xyz --gfn 2 --alpb water --grad --etemp 0 --acc 0.0001 --iterations 500 --norestart --parallel 1`.
The reference charge threshold is 2e-9 e. Check the total and solvent
energies, Mulliken charges and every force component after each pair.
On an AMD EPYC 9754 with one thread per program, the best times in five
alternating pairs after warm-up for 100 residues (703 atoms) were
21.7600 s for Atomiverse and 33.3979 s for xtb 6.8.0.

At 120 residues (843 atoms, 2286 orbitals), the best of five pairs
after warm-up was 33.5414 s for Atomiverse and 54.5901 s for xtb 6.8.0
(1.63 times as fast). CPU time divided by wall time was 0.9999 for
Python and 0.9934 to 0.9977 for xtb 6.8.0. The largest absolute errors
were 1.57e-8 eV in the total, 2.74e-8 eV in the solvent contribution,
7.86e-9 e in charge and 3.01e-8 eV/Å in force. In separate sizing runs,
xtb 6.8.0 reached the 120 s limit at both 120 and 140 residues.
All five paired measurements at 120 residues finished within 96 s per call.

See [`semiempirical/nddo_forces/README.md`](semiempirical/nddo_forces/README.md)
and [`semiempirical/nddo_energy/README.md`](semiempirical/nddo_energy/README.md)
for the timing boundaries and the Nsight captures.

How to measure, compare and capture is in
[docs/developer/profiling.md](../../docs/developer/profiling.md).

### vibration

`vibration.phonon-polarizations-cpu` measures a 201-point path from
−½ to ½ along an alternating C/Si chain (32 basis sites, 64 and 68 Å
bonds). Eight repeats give a 256-site supercell. The LJ Hessian is
prepared before warm-up. The default `modes` variant retains both
complex arrays and checks Hermiticity and column orthonormality after
timing. Use `--variant frequencies` for eigenvalues only. For a shorter
profile, `--size 16` keeps the same path with 128 supercell sites.

```bash
atv_perf run --case vibration.phonon-polarizations-cpu --variant modes --size 32 --threads 1 --warmup 1 --repeats 5 --json -
```

## Separate executables

These two are not `atv_perf` cases, so they stay outside `atv_perf`:

| Binary | Source | Gate | Why separate | Run |
| --- | --- | --- | --- | --- |
| `bench_nddo_allocations` | `semiempirical/nddo_forces/count_allocations.cpp` | SEMIEMPIRICAL | It replaces the global `operator new` to count C++ allocations and requested bytes of the NDDO derivative primitives and public CPU force calls; linked into `atv_perf` it would count every case. | `bench_nddo_allocations OUTPUT.json [AM1\|RM1\|MNDO\|PM3]` |
| `run_atv_gaff` | `md/run_atv_gaff.cpp` | MD, POTENTIALS, NEIGHBOR, KSPACE, `ATV_USE_MPI` | An MPI GAFF MD engine (`lj/cut/coul/long` + PPPM, Nosé–Hoover NVT/NPT, optional SHAKE); it reports its own times. | `mpirun -np N run_atv_gaff --data D [--ff F] [--steps N --warmup N] [--npt] [--shake] [--mesh K]`, or `--single-point --alpha A --mesh K --forces-out FILE`; the flag list is in the source header. |

### Real-time RHF impulse

Run `atv_perf run --case 'scf.rt-tdhf-*' --variant warm --size 16 --steps 10`
for self-consistent propagation or replace `warm` with `frozen` for diagonal
evolution. Each sample includes a fresh RHF solve, a z impulse of 1e-4
atomic units and steps of 0.01 atomic time units. Size counts STO-3G waters
at 4 Å spacing. The CUDA dense index limit allows at most 30 waters.
The CPU reference allows up to 22000 MB for integral caching. The final
electron count must agree with ten per water within 1e-9.
