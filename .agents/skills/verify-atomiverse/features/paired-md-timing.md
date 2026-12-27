# Paired MD timing for the archived baseline

These commands reproduce the harmonic and PME workloads at product commit
`afbab02fff90b2231695d11f085b45186a1f9edc`. The verifier imports that
revision's `benchmarks/compare/pme-proof/run.py` and checks the product SHA,
FP64 cache, build source and imported package locations. Record the clean
verification checkout's SHA separately.

This replay cannot qualify the current `autodev/pme-proof` branch. At
`cefa923e44090e6bf0f7db973981774a93aed860` its PME benchmark explicitly
enables component profiling and measures 100 steps after a five-step warm-up.
The archived revision uses CPU profiling by default and measures five steps.
Keep the revision and budget checks in force even if the longer schedule
cannot fit in one job.

## Prepare the baseline

Run once from the verification checkout on the submission host. Create a
disposable detached baseline on shared storage so all jobs see the same
sources without moving the shared product checkout. If the path already
exists, check for an active replay before reusing it.

```bash
R=/mdata/lijichen/molcrafts/Atomiverse
P=$R/.tack/tmp/fix-paired-md-timing-client/baseline
git -C "$R" worktree add --detach "$P" afbab02fff90b2231695d11f085b45186a1f9edc
```

## Testbox

Submit the following setup and build blocks together in a testbox job.
Run each timing replay in its own 7200-second testbox job with the same
setup block first. Use the job's stdout as JSON Lines evidence for each
replay. Keep each pair on one host. Do not share a running build with a replay.

```bash
set -eo pipefail
R=/mdata/lijichen/molcrafts/Atomiverse
P=$R/.tack/tmp/fix-paired-md-timing-client/baseline
S=/mdata/lijichen/molcrafts/atv-wt/atv-verification/.agents/skills/verify-atomiverse
B=/tmp/tack-work/atomiverse/fix-paired-md-timing-client
L=$R/.tack/oracles/lammps
export PATH=/opt/atv-venv/bin:$PATH LD_LIBRARY_PATH=$R/.tack/deps/rust/lib
deadline=$(python -c 'import time; print(time.monotonic()+7100)')
mkdir -p "$B"
export TMPDIR=$B PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd "$P"
test "$(git rev-parse HEAD)" = afbab02fff90b2231695d11f085b45186a1f9edc
test -z "$(git status --porcelain)"
```

Build and reproduce the independent pins before timing. Keep the printed
pins with the external evidence. Write the revision receipt only on success.

```bash
(
  unset PYTHONPATH
  export LD_LIBRARY_PATH=$L/lib:$LD_LIBRARY_PATH
  "$L/bin/python" -B -c 'from lammps import lammps; s=lammps(cmdargs=["-log","none","-screen","none"]); print(s.version()); assert s.version()==20250722 and s.extract_setting("world_size")==1; s.close()'
  "$L/bin/python" -B tools/lammps_oracle/pin_bond_harmonic.py | tee "$B/pins"
  diff <(grep '^{"lammps"' regressions/forcefield/bond-harmonic-coincident-zero-rest/REFERENCE.md) "$B/pins"
  "$L/bin/python" -B tools/lammps_oracle/pin_pme.py | tee "$B/pme"
  cmp "$B/pme" regressions/longrange/ewald-pme/lammps-20250722.jsonl
) & pins=$!
python -B "$S/test_paired_md.py" & tests=$!
CTEST_J=64 "$R/.tack/deps/build.sh" "$P" "$B/base-cpu" 'atv_tests _atomiverse' affected \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_KSPACE=ON -DATV_BUILD_PYTHON=ON
wait "$pins"
wait "$tests"
git rev-parse HEAD > "$B/base-cpu/paired.sha"
```

For the first replay use the following command.

```bash
python -B "$S/paired_md.py" harmonic "$R" "$P" "$B/base-cpu" "$deadline"
```

For the second replay run the same setup and this command.

```bash
python -B "$S/paired_md.py" pme "$R" "$P" "$B/base-cpu" "$deadline"
```

After both jobs finish, remove only the disposable baseline from the
submission host. Keep the build directory for subsequent checks.

```bash
git -C /mdata/lijichen/molcrafts/Atomiverse worktree remove \
  /mdata/lijichen/molcrafts/Atomiverse/.tack/tmp/fix-paired-md-timing-client/baseline
```

## Reading the evidence

The start record identifies the host, product, verifier and load. The
runner reads the entire successful child log and verifies all eight dimer
records or all 32 PME records before timing. It checks their identities
and finite results in replay order. Only failure diagnostics use a log tail.
The prerequisite record gives the child interval and checks. Each trial records
PID, monotonic start and end, wall_s including setup, exit, case, engine,
version, rep, steps, settings, seconds and potential energy pe. All trials
use one thread and 46,656 atoms. Each starts in a fresh process.

* Harmonic follows the time step of
  `bond-harmonic-coincident-zero-rest/simplify-58f4b2c0a.jsonl`.
  Four LAMMPS dimers check Evaluate and MD with exact zeros and 1e-8 relative
  tolerance. One seed-424 fluid supplies the binary arrays and LAMMPS data.
  The zero, mixed and positive cases each time 40 steps after three untimed
  steps. Both workers report the settings they use from harmonic_bulk.py.
  The runner compares them with the archived requirements. Seconds covers the public run call. Warm-up time and bond energy
  are warm and ebond.
* PME checks the archived regression and the bulk Ewald bounds 12 and 16
  at cutoff 14 (1e-12 relative), then cutoff 12 against 14 (1e-8).
  CPU 144³/order 12 and matched overlay 360³/order 7 must meet 1e-8 for
  energy, all forces and all virials at both nominal and 25% larger meshes.
  Native PPPM is diagnostic throughout. Rep 0 warms up each engine.
  Seconds uses the MD profile loop or the LAMMPS loop line for five steps.
  The 100-step schedule is a distinct rejection control in
  `test_paired_md.py`. The CLI never converts a requested 100 steps to five.

Only five complete CPU-first pairs per case qualify for the minimum t_s
and t_oracle_s. Check the final done record and load. Reject a missing
terminal record, nonzero exit or rejected stage. Wrong inputs, failed
checks, incomplete steps, overlaps and invalid timings invalidate the run.

The last argument is an absolute monotonic deadline on the test host.
Prerequisites consume that budget. Before each launch the runner adds
15 seconds for shutdown to the sum of projected remaining child costs,
including diagnostics. For each participant it takes the largest observed
wall time after scaling only the timed portion by requested / observed
steps. Unseen participants have no estimate until their first completion.
A projected overrun reports projected_s and remaining_s. The deadline also
limits each child, with process-group termination on timeout.
