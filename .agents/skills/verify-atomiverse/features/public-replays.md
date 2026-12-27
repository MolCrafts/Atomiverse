# Public CPU and CUDA replays

Read [backend states](../../../../benchmarks/roadmap.toml) in the product
checkout. At `527228c7e` only `dft.d3zero.forces` has a dedicated catalogue
entry among these features. The results below describe the archived FP64
CPU and RTX 5090 runs. See [SLLOD](drivers.md#sllod-xy-shear) for flips.

## Recheck saved arrays

Run from the integration root. These commands use the original checkers
and pins. They do not execute the current product.

```bash
tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 -- bash -s <<'REPLAY'
set -euo pipefail
W=../.tack-worktrees/.tack-autodev-evidence/atomiverse-capability
F=$W/cuda-freeze/verify5
Q=$W/fire/verify-51cc5da6
M=$W/fixed-atom-minimize/verify-7c7ce5f9
(cd "$F/gpu" && python3 -B ../check.py) &
f=$!
python3 -B "$Q/check.py" "$Q/gpu/cpu.out" "$Q/gpu/gpu.out" &
q=$!
python3 -B "$M/check.py" "$M/gpu/cpu.log" "$M/gpu/gpu.log" &
m=$!
wait "$f"
wait "$q"
wait "$m"
REPLAY
```

## Fresh runs

Use the [job procedure](../SKILL.md#fresh-fp64-comparison) with each
feature's saved recipe and fresh source checksums. Use the W, F, Q and M paths
from the replay block. W is the
worker evidence root above and `E=../.tack-autodev-evidence/atomiverse-capability`.
Paths to clients start at `regressions/`. Leave JOBS unset because plain
`nproc` can inherit a one-thread OpenMP limit. For LAMMPS, instantiate
the library before building. Freeze used staged `libmpi.so.12` and
`mpich/` from run directory `cuda-freeze-cuda-3cd578659-verify5`.

### Freeze and deformation

- **cuda-freeze** at `3cd578659`. Follow `$F/run.sh` and `client.cmake`.
  Run `freeze_client cpu` and `freeze_client cuda` from
  `dynamics/freeze/client.cpp`. MD registers FixFreeze with
  `set_observer` and continues on the same Frame. Both matched 216
  LAMMPS 20250722 values including both Verlet kicks and reordered tags.
  The checker reads all three JSONL files from its working directory.
- **deform-python** at `311b758`. Follow `$E/deform-python/verify311b758/run.sh`.
  With the built extension in the source package, run
  `/opt/atv-venv/bin/python -B regressions/md/deform/uniaxial.py --cuda`.
  This exercises `MD.set_deform` and `MD.run` on both devices.
  All 12 cases per backend matched LAMMPS 20250722. See
  `gpu/results.json` and both `gpu/control-*.log` files there.

### Restraints

- **rmsd-restraint** at `2d8c88f4`. Use the successful
  `$W/rmsd-restraint/verify2d8c88/b/run.sh` and its `check.py`.
  For a clean stage, require successful rsync and omit the archived
  retry overlay. The retry needed a revision-specific changed.tar.gz
  after rsync failed on REFERENCE.md. Verify all source checksums.
  It feeds `rmsd_cpu` and `rmsd_gpu` from `sampling/rmsd/rmsd.cpp`.
  Evaluate takes HarmonicBias via `set_evaluator_ref`. Both matched
  seven OpenMM 8.6.1 cases including permuted tags and degenerate fits.
  See `b/results.json` and `b/negative.log`.
- **cuda-umbrella** at `6156f705`. Use
  `$W/cuda-umbrella/verify-6156f705/gpu/{run.sh,check.py,input}`.
  The checker feeds `cpu_windows` and `cuda_windows` from
  `sampling/umbrella/umbrella_dihedral.cpp`. Register the bias with
  `on(evaluate::Phase::evaluate).add_ref(bias)`. Both matched OpenMM
  8.6.1.dev-b399af4 for distance, angle and dihedral windows in both
  row orders. See `gpu/results.json`. For independent MD timing trials
  construct a new driver for each fresh Frame as in `gpu/md.cpp`.

### Minimization

Use `Minimize::set_optimizer_ref` and `run(frame, budget)`.

- **fire** at `51cc5da6`. Follow `$Q/run.sh` for `cpu_fire` and
  `gpu_fire` from `minimizer/fire-quadratic/replay.cpp`. Both matched
  the analytic trajectory in `pin.out` and preserved physical velocities.
  Use `$Q/control/run.sh` for the offline mutation build. The first
  job was cancelled during the rebuild after saving both outputs.
- **fixed-atom-minimize** at `7c7ce5f9`. Follow `$M/run.sh` for
  `cpu_fixed` and `verify_fixed` from `minimizer/fixed-atom/minimize.cpp`.
  Set the Frame's `fixed` column. Seven CPU and six CUDA cases matched
  analytic and OpenMM 8.6.1 references with exact anchors and images.
  Both cover CG and LBFGS. CPU also covers FIRE and periodic CG.
  CUDA also covers steepest descent. See `$M/errors.jsonl`.

### Molecular D3(0)

For **molecular-d3-zero** at `2080f251`, use
`$E/molecular-d3-zero/verify2080/job/{run.sh,check.py,client.cmake}`.
Build HF for SM 80. The job checker feeds `d3_evaluate` and
`d3_evaluate_cuda` from `scf/dispersion/molecular-d3-zero/evaluate.cpp`.
Both public Evaluate drivers with `scf::D3Zero` matched simple-dftd3
1.7.0 directly for ten geometries, translations and the 512-atom
aggregate. See `gpu/results.json` and `gpu/time.jsonl`. The aggregate
timings include process startup and teardown.
