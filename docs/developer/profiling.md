# Profiling

Where a run's time goes, recorded by the run itself. Every driver owns one
`ATV::Profile` (`core/profile.h`) on its backend; components never see a
registry, only the `ATV_PROFILE_SCOPE` macro.

## Data model

A **site** is one thing that is timed. Its key is a path:

```
<node>/<phase>/<component>[/<scope>]
md/force/lj/cut/coul/long
md/force/pppm/pppm/fft          # a scope inside the pppm launch
md/runtime/comm_forward         # Runtime-driven halo exchange
```

| Part | Source |
| --- | --- |
| `node` | the loop: lower-case `PhaseKind` of the plan (`md`, `minimizer`, `evaluate`, `scf`, ...) — `Plan::node_name()` |
| `phase` | the phase name of the slot (`Plan::phase_name(slot)`, stamped from `phase_names(PhaseEnum{})` at build); `runtime` for the Runtime's own comm / force-flush sites |
| `component` | `Component::name()` |
| `scope` | the literal of an `ATV_PROFILE_SCOPE` region, only on scope sites |

Each site has a **category**, the section it reports under:
`pair`, `bond`, `kspace`, `neigh`, `comm`, `output`, `modify`,
`electronic`, `other`. It is declared by the component, never inferred from
its name:

```cpp
ProfileCategory profile_category() const override { return ProfileCategory::bond; }
```

The Kind bases give the defaults: `Potential` → pair, `Recorder` and
`AsyncConsumer` → output; `Integrator`, `Thermostat`, `Barostat`,
`Constraint`, `Observer`, `Optimizer`, `Mover`, `Bias`, `PathCoupling` →
modify; `NeighborList` → neigh; `Semiempirical`, `GPW` and the
CUDA `SCF` → electronic. Bonded styles (the bond / angle / dihedral /
improper bases) override to bond, `KSpace` to kspace, and the standalone
components (`Deform`, `FixMove`, `QEq`, `ConstPot*`,
`InitVelocity`, ...) to modify. Anything else is `other`. A nested driver's
slot is electronic when the nested loop is an HF node, else other.

A site accumulates a `ProfileStat`: `calls`, `total_s`, `min_s`, `max_s`,
`sumsq_s2`, plus integer metrics. The profile also carries the loop wall
(`loop_seconds`), the completed `steps`, and the owned / ghost row gauges.

**No allocation on the hot path.** Component sites are registered when the
plan is (re)loaded; a scope site is created on its first entry through a
fixed-capacity index (`Profile::kMaxSites` sites, interned scope literals).
A sample for an unknown site is counted in `dropped_samples` and the JSON says
`"incomplete": true`.

**Two instances, one key.** A plan may hold two instances of one component
in one phase (two `PairLJCut` with different type masks). Sites are
registered with the instance pointer: the first keeps the plain key, the
`n`-th distinct instance gets `#<n>` appended to its component
(`md/force/lj/cut`, `md/force/lj/cut#2`). The same instance registered
again maps to its existing site. When a component is destroyed, the driver
calls `Profile::release`, and the next instance under the same key continues
its site. An electronic method builds new stages for every solve, so a
trajectory keeps one site per stage.

## Levels

| Level | Records |
| --- | --- |
| `off` | nothing |
| `components` | one interval per component launch and Runtime comm call |
| `scopes` | plus `ATV_PROFILE_SCOPE` regions inside components |
| `trace` | plus one trace event per interval (a fixed ring of `Profile::kTraceCapacity` events; on CUDA the offsets are from a run-origin event) |

Defaults: CPU `components` (it feeds the end-of-run summary), CUDA `off`
(event-record nodes in every step graph cost a few per cent, see
[CUDA](#cuda)).

## Public API

C++, on every driver (`ATV::Driver`, both backends):

```cpp
sim.enable_profiling(ATV::ProfileLevel::scopes);  // before run(); clears samples
sim.run(frame, 1000);
const ATV::Profile& p = sim.profile();
std::cout << p.json();                            // atomiverse.profile/1
```

`enable_profiling` clears the samples (sites stay), so a call after a warm-up
starts a fresh measurement. The level sticks across runs.

Python (`MD`, both devices):

```python
sim.enable_profiling("components")
sim.run(frame, 1000)
doc = sim.profile()  # dict parsed from profile().json()
```

Under the MPI launcher a Python `run()` is a task on fresh rank drivers, so
`enable_profiling` / `profile` refuse there; profile without the launcher.

Inside a component:

```cpp
void PPPM::launch(const LaunchContext& ctx) {
    {
        ATV_PROFILE_SCOPE(ctx, "pppm/fft");   // a string literal
        fft_.forward(...);
    }
}
```

A scope is attributed to the component site that is running, so its key is
`<node>/<phase>/<component>/<literal>`. It costs two clock reads at
`scopes` and above and nothing below. On CUDA the same macro records two
events on `ctx.runtime.stream` (see below).

Metrics (`Metric`) are integer counters beside a site's time. Only metrics
something consumes are filled:

| Metric | Producer |
| --- | --- |
| `launches` | CUDA: host enqueues of a component; a graph replay adds none, so `launches < calls` shows the graph at work |
| `neighbor_rebuilds` | CUDA: device-decided rebuilds of `cuda::NeighborList`, counted on the device |
| `iterations` | both backends: the iterations a nested loop ran (SCF cycles of an electronic node), on the parent's `nested_driver` site. CUDA NDDO adds each solve’s count on the device before retrieval |
| `bytes_d2h`, `bytes_h2d` | CUDA: host-known asynchronous copies inside the run (`EventRing::count`): the fault-word poll on `<node>/runtime/fault_poll`, the minimizer’s metric copies and CUDA NDDO’s optional device-policy flags and Check record count. NDDO transfers final metrics at retrieval |
| `allocations`, `allocation_bytes` | CUDA: device allocations of a component's `build()` (`cuda::device_malloc`, counted by an `AllocationScope` the Backend opens around it); a `nested_driver` site includes its plan's |

Device counters live in one block of `kMaxSites × Metric::kCount` words
owned by the event ring (`EventRing::counter(metric)` returns the slot of the
launch in flight, null when not profiling); `retrieve()` folds it into the
profile. Host-known counters go through `EventRing::count(metric, value)`
(CUDA) or `Profile::add`: an amount counted while a step segment is captured
is stored with that graph instance and added on every replay (`arm`), so a
copy that the step graph replays is counted once per step. Every engine
device allocation goes through `cuda::device_malloc`
(`cuda/device/allocation.cuh`); library allocations (CUB temporaries, cuFFT
plans) are not seen.

## JSON (`atomiverse.profile/1`)

`Profile::json()` is the only machine export.

| Field | Meaning |
| --- | --- |
| `schema` | `"atomiverse.profile/1"` |
| `backend`, `clock` | `"cpu"` / `"steady_clock"`, `"cuda"` / `"cuda_event"` |
| `level` | the recording level |
| `ranks` | ranks of the reduction (1 for a rank-local profile) |
| `steps`, `loop_seconds` | completed steps and loop wall [s] |
| `dropped_samples`, `incomplete` | samples that had no site |
| `sites[]` | `key`, `node`, `phase`, `component`, `scope`, `category`, `calls`, `total_s`, `min_s`, `max_s`, `sumsq_s2`, `rank_min_s`, `rank_avg_s`, `rank_max_s` (null unless reduced), `metrics` (non-zero only) |
| `gauges` | `nlocal`, `nghost` at the last step (null when unknown) |
| `trace[]` | `site`, `step`, `t0_ns`, `t1_ns`, `stream` (`trace` level) |

Non-finite numbers serialize as `null`.

## Nested drivers

A nested loop (an SCF node inside an MD step or an `Evaluate`) records its
own component sites, `<child node>/<phase>/<component>` (`scf/fock/...`),
into the parent's profile on both backends; the parent's `nested_driver`
site is inclusive and carries the child's `iterations`. On the CPU the
child's sites are registered on its plan's first dispatch through
`Runtime::step_plan` and reused afterwards (`Runtime::NestedSites`), so a
nested step allocates nothing; a line-search replay of the parent
(`run_stage`) stays untimed, while a nested driver it re-enters still records
its own sites.

## Ranks and the end-of-run table (CPU)

`cpu::reduce_profile(profile, ctx)` (`cpu/record/profile_report.h`) reduces
over the **driver's domain communicator** — `ctx.md.dd->cart_comm` when the
run is decomposed over more than one rank, else this rank alone (a full
replica never meets another replica in a collective). The ranks first agree on
a hash of the component site table; a mismatch throws on every rank with a
how-to (component names must not depend on rank-local data). Component sites,
category totals, the loop wall and the row gauges get `rank_{min,avg,max}`;
scope sites stay rank-local.

`cpu::md::MD` prints, at the end of each `run()` while the level is at least
`components`: the section table (min / avg / max / %varavg / %total per
category, then Loop), the load-balance line, a per-component table (max over
ranks), the scope table (rank 0) and the memory breakdown
(`reduce_memory` / `emit_memory_table`, bucketed by declared category).
`Remd` and `HRemd` disable profiling
on the inner MDs. Free and harmonically trapped `Pimd`
rotates normal modes directly and has no inner MD profile.

## CUDA

At `components` and above the Backend owns a `cuda::EventRing`
(`cuda/device/event_ring.cuh`): a fixed pool of event pairs
(`EventRing::kDefaultCapacity`) bound to the profile. It is reachable as
`ctx.runtime.profile` (null when profiling is off). Nothing in the run loop
waits on the device:

- An eager launch records a start and a stop event around
  `Component::launch` on its stream (main or deferred lane).
- `step()` and `sync()` harvest the oldest completed intervals with
  `cudaEventQuery` (`harvest_ready`); an interval still in flight stays
  queued.
- `retrieve()` harvests everything after its synchronization
  (`harvest_all`) and folds the device counter block; an interval that never
  closed is counted as dropped.
- A full ring drops the new sample and counts it in `dropped_samples`; it
  never waits. Raise the capacity rather than lowering
  the level when `dropped_samples` is not 0.

The loop wall and step count are closed at `retrieve()`.

### Graph-mode timing

Step segments are captured once per signature (components and their graph
epochs, phase, evaluation flags, rRESPA level) and kept across `run()`
calls: the reload of an unchanged plan at every continued `run()` replays
them, so a steady run instantiates no graph. A profiling-level change
between `off` and timing recaptures once.

Profiling does not turn CUDA graphs off. When a step segment is captured,
each component launch inside it records two external events
(`cudaEventRecordWithFlags(..., cudaEventRecordExternal)`), which become
event-record nodes of the graph. `EventRing::end_capture` resolves them into
the segment's `GraphBrackets`. Before each replay `EventRing::arm` points
every node of the instance about to launch at a fresh pair of ring events
(`cudaGraphExecEventRecordNodeSetEvent`), so each replay's interval is an
ordinary ring entry that `harvest_ready` collects with `cudaEventQuery`.
When the ring is full the nodes are pointed back at their placeholder events
and the sample is dropped.

Measured on an RTX 5090 (driver 590.48.01, CUDA 13.0):

| Question | Finding |
| --- | --- |
| Does `cudaGraphLaunch` block the host until the previous launch of the same exec retires? | No. With one fixed event set per `GraphRing` instance, a host that queries before re-launching lost 297 of 300 samples; the events had been re-recorded by later replays. |
| Is the elapsed time between two event-record nodes accurate? | Yes: 0.141 ms against 0.148 ms for the same kernel bracketed eagerly. |
| Inside a conditional (IF) body, and from an eager origin event to a graph event? | Both work (`trace` offsets use the latter). |
| Re-pointing nodes at ring events per replay? | 1000 of 1000 replays harvested, 0 dropped, min/max 0.139/0.142 ms. `SetEvent` costs about 0.06 µs per node. |

Granularity is per component, not per segment. A component whose own work is
a prebuilt graph spliced in as a child node (`KSpacePME`, the neighbor
rebuild) is timed as one interval; its `ATV_PROFILE_SCOPE` regions are
skipped while it captures a graph of its own. At `scopes`, `KSpacePME`
enqueues its stages instead of splicing its graph, so `pme/tables`,
`pme/spread`, `pme/fft` (forward and inverse), `pme/solve` and
`pme/interp` appear as scope sites. That is the only level at which the
captured program differs.

**Nested drivers** (an electronic loop inside an MD step) record their own
component sites into the same profile. The parent's `nested_driver` site is
inclusive: it contains the nested sites.

### Overhead

Measured on the same RTX 5090, `cuda::md::MD`, metal units, velocity Verlet
with 7 or 8 components, graphs on. Wall per step, `run()` after a 200-step
warm-up, median of 5 runs (3 for PME):

| System | `off` | `components` | `scopes` |
| --- | --- | --- | --- |
| LJ 4,096 atoms (launch-bound, about 80 µs/step) | 83.3 µs | 96.2 µs (+15 %) | — |
| LJ 32,768 atoms | 267 µs | 279 µs (+4.6 %) | — |
| NaCl 4,096 ions, `PairLJCutCoulLong` + `KSpacePME` | 316.4 µs | 333.0 µs (+5.3 %) | 349.4 µs (+10.5 %) |

The cost is on the device: 14 to 16 event-record nodes per step graph and
about 1 µs of host `SetEvent`/`cudaEventQuery` work per step. It is a
fixed cost per step, so it shrinks as the step grows. Profiles of very short
steps over-state the share of small components by about 1 µs each.

### NVTX

CUDA builds always compile NVTX v3 (header-only `nvtx3/nvToolsExt.h` from
the toolkit; no CMake target and no extra link). Without a tool attached each
call is a no-op. On HIP the calls compile to nothing.

- Domain `atomiverse`, one NVTX category per `ProfileCategory` (named
  `pair`, `kspace`, ...).
- Every message is a registered string equal to the Profile key, so an NVTX
  range and a profile site carry the same name.
- Only Backend code emits ranges: `<node>/build`, `<node>/run` (first
  profiled step to `retrieve`), `<node>/step` (payload: step index),
  `<node>/retrieve`, one range per component launch, and scope ranges at
  `scopes` and above. A captured launch pushes its range at capture time, so
  in a timeline it marks the capture (once per graph instance), not every
  replay; replayed kernels show under `<node>/step`, and the per-replay
  component times are the profile's.
- Build, run, step and retrieve ranges are emitted at every level, including
  `off`. Component ranges need `components` and scope ranges need
  `scopes`: their names are the sites', which exist only while profiling.

```bash
# Timeline with NVTX ranges; graphs on. Node-level graph trace shows each
# replayed kernel instead of one graph launch.
nsys profile -t cuda,nvtx --cuda-graph-trace=node -o md ./my_md_driver
nsys stats --report nvtx_sum md.nsys-rep         # range names == Profile keys
nsys stats --report cuda_api_sum md.nsys-rep     # no *Synchronize inside md/run

# Kernel metrics with the NVTX context recorded; graph kernels are profiled
# one node at a time. Filter by kernel name: a replayed graph runs under the
# step range, not under the component range pushed at capture time.
ncu --nvtx --graph-profiling node -k regex:pme --set full -o pme ./my_md_driver
```

Checked on the RTX 5090 with an LJ MD run of 32,768 atoms and 1,000 steps at
`components`:

- Between the `md/run` start and `md/retrieve` there were 0
  `cudaEventSynchronize`, 0 `cudaStreamSynchronize` and 0
  `cudaDeviceSynchronize` calls. There were 1,000 `cudaGraphLaunch`,
  14,000 `cudaGraphExecEventRecordNodeSetEvent` and 8,340
  `cudaEventQuery` calls.
- The three `cudaStreamSynchronize` calls are inside `md/retrieve`.
- The NVTX component range names were `md/initial_integrate/velocity_verlet`,
  `md/neighbor/neighbor_list`, ..., `md/force/lj`. They are identical to the
  Profile keys in `profile().json()`.

### Multi-GPU

`cuda::md::MultiGpu::enable_profiling(level)` registers one site per phase and
device, `multi_gpu/<group>/<phase>@gpu<s>` (for example
`multi_gpu/step/compute_forces@gpu1`). The group is `step`
(`integrate_first`, `forward_comm`, `compute_forces`, `integrate_final`, ...) or
`reneighbor` (`migrate`, `cell_sort`, `build_halo`, `nlist`, ...). It also creates one event ring per device on that device's
stream; `profile()` returns the profile. `run_nve_pe`
harvests every step and closes the loop after its final synchronization. The
host NVTX range of a phase is named without the `@gpu<s>` suffix, since it
spans every device. The step loop of a run is the NVTX range
`multi_gpu/run` and its end-of-run wait `multi_gpu/retrieve`: the loop
keeps every count on the device, so an `nsys profile --trace=cuda,nvtx` of
the `md.multi-gpu-nve-cuda` case of `atv_perf` shows no synchronize and no blocking `cudaMemcpy`
inside `multi_gpu/run`: a CUDA loop stays on the device.

## Workflow

The engine records; the `atv_perf` executable times the native cases
([benchmarks/perf/README.md](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/perf/README.md)). It
needs a build with `-DATV_BUILD_BENCHMARKS=ON`; the preset `cuda-perf` makes one in
`build-cuda-perf`.

### Run

```bash
build-cuda-perf/bin/atv_perf list
build-cuda-perf/bin/atv_perf run --case md.residency-cuda --variant lj-nve \
  --steps 2000 --repeats 7 --threads 1 --json before.json
```

The JSON holds one `atomiverse.perf-result/2` record per case and variant: the
samples, the checks and the build, host and device. `--timing
components|scopes|trace` attaches the engine profile to each result; such a
run is instrumented: never compare it. `--param KEY=VALUE` (repeatable)
passes an option to the case; the options each case reads are in
benchmarks/perf/README.md. Leave `OMP_PROC_BIND` and `OMP_PLACES` unset.

### Compare

Two builds run in turn on one device, so drift hits both sides alike:

```bash
build/new/bin/atv_perf ab --before build/old/bin/atv_perf \
  --case 'component.pair.*' --threads 1
```

`ab` runs before, after, after, before (`--rounds` repeats that) and compares.
Results saved earlier compare with

```bash
atv_perf compare --before old-1.json old-2.json --after new-1.json new-2.json
```

Both print one row per case: the ratio of the medians with a bootstrap interval
and a verdict, and exit 1 on a regression. `regressed` and `improved` need the
whole interval beyond the `threshold` of the case (3 % by default) and a
difference above its `floor_seconds`; `inconclusive` means more samples are
needed. A pair is `ineligible`, with the reason and no ratio, when a check
failed, a run was instrumented, the GPU throttled, a side has fewer than five
samples, or build, host or device differ.

Look at `gpu_clocks` in the result before believing a CUDA ratio: the clock must
be steady. Raise `--warmup` when the first sample stands out: the clock ramps up
for about 0.3 s, and the driver compiles kernels at the first launch when the
build lacks the architecture of the card.

### Nsight

```bash
# Timeline of one sample
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
  --trace=cuda,nvtx --cuda-graph-trace=node -o residency \
  build-cuda-perf/bin/atv_perf run --case md.residency-cuda --variant lj-nve \
  --threads 1 --repeats 1 --profile
```

The sample is the NVTX range `atv_perf/sample/0`. The loop stays on the device when the
stepping thread neither synchronizes, allocates nor copies device data to
pageable memory before its last launch of the sample. Drop the two
`--capture-range` options to record the whole process, with
`--cuda-memory-usage=true` for the GPU memory events.
