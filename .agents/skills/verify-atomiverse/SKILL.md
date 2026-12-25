---
name: verify-atomiverse
description: Verify public CPU and CUDA pairs, torsions, SHAKE, SLLOD, FixAddForce, PPPM, freeze, deformation, restraints, minimization and molecular D3(0) against archived references.
---

# Verify Atomiverse

For Python Evaluate mirrors and LJ cutoff shifts, use [the saved comparisons](features/evaluate.md).
Start with [the feature map](features/README.md). For screened LJ or SHAKE,
follow [the paired replays](features/paired.md) from the product checkout.
For CHARMM, Fourier, CVFF or harmonic impropers, use [four-atom replays](features/torsions.md).
For the three CPU dimer spot checks, use Launch through Drive. For the full radial
CPU and CUDA comparison, start at [Radial matrix](#radial-matrix).
Run Bash from the product worktree under test. Launch locates the sibling
verification worktree. Export `S` first if its skill directory differs. The verification branch
alone may lack the landed product sources. Use Python 3.10+.

## Launch

Build only the client and its dependencies. CMake includes the extra target for
this build alone. A successful launch leaves an executable and prints the evidence
directory. Inspect its build.log on failure. Each shell gets private build
and evidence directories, so simultaneous runs can share the source tree.
Keep the same Bash shell through Cleanup. Only testbox sees the private
build under /tmp. Use the slot array for every command that accesses it.

```bash
set -euo pipefail
R=$(realpath ../../../tack-runs)
S=$(realpath "${S:-../atv-verification/.agents/skills/verify-atomiverse}")
test -x "$S/check.py"
mkdir -p ../.tack-autodev-evidence/atomiverse-capability/verifier
E=$(mktemp -d ../.tack-autodev-evidence/atomiverse-capability/verifier/run.XXXXXXXX)
E=$(realpath "$E")
slot=(tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 --)
B=/tmp/autodev-atv/verify-${E##*.}-cpu
git rev-parse HEAD > "$E/commit"
unset CARGO_HOME_OVERRIDE
export ATV_TEST_TIMEOUT=10 CTEST_J=64
"${slot[@]}" bash -ec 'mkdir -p "${1%/*}" && mkdir "$1"' _ "$B"
echo "$E"
"${slot[@]}" "$R/atv-deps-next/build.sh" "$PWD" "$B" verify_pairs "" -DATV_BUILD_CUDA=OFF \
  -DATV_BUILD_{MD,MC,PATH,VIB,MINIMIZER,SEMIEMPIRICAL,ANALYSIS,IO}=OFF \
  -DCMAKE_PROJECT_Atomiverse_INCLUDE="$S/pairs.cmake" > "$E/build.log" 2>&1
"${slot[@]}" test -x "$B/verify_pairs"
```

## Doctor

Check dynamic dependencies and FP64 storage and arithmetic before running.

```bash
"${slot[@]}" ldd "$B/verify_pairs" | tee "$E/doctor.log"
! grep -q 'not found' "$E/doctor.log" || exit 1
"${slot[@]}" grep -Fx 'ATV_REAL_STORAGE:STRING=double' "$B/CMakeCache.txt"
"${slot[@]}" grep -Fx 'ATV_REAL_WORK:STRING=double' "$B/CMakeCache.txt"
```

## Drive

Generate the external reference once. The script checks LAMMPS 20250722
and reads both `in.dimer` and `in.fene` under `tools/lammps_oracle/inputs/radial/`.

```bash
"${slot[@]}" env LD_LIBRARY_PATH="$R/oracles/lammps"/lib \
  "$R/oracles/lammps"/bin/python tools/lammps_oracle/pin_radial.py > "$E/lammps.jsonl"
```

**CPU** — Run the public `ATV::cpu::Evaluate::run(Frame&)` client. Logging
shares stdout with JSON. Keep it off. Run WCA first, then use the other map
commands in the same shell if needed.

```bash
style=wca
"${slot[@]}" env ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" "$style" > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

## Radial matrix

For fresh data go to [Fresh FP64 comparison](#fresh-fp64-comparison).
Use the product checkout containing `regressions/forcefield/radial/pairs.cpp`.
The same client runs both backends. To recheck the archived comparison without
building, run from the product worktree root on the Tack host.

```bash
set -euo pipefail
D=../.tack-autodev-evidence/atomiverse-capability/cuda-radial-tile/merge2-0cb095462
cat "$D/commit" "$D/merge"
python3 "$D/check_matrix.py" "$D/gpu/cpu.jsonl" > /dev/null
python3 "$D/check_matrix.py" "$D/gpu/gpu.jsonl" > /dev/null
python3 "$D/check_matrix.py" "$D/gpu/gpu.jsonl" "$D/gpu/cpu.jsonl" > /dev/null
```

The first two calls use `lammps.jsonl` beside the checker. The third compares
CUDA with CPU. A replay verifies saved arrays only.

### Fresh FP64 comparison

Complete Launch, Doctor and Drive on the host first. Keep the shell variables
and use the same product revision. The verifier evidence directory below
supplies the job recipe, client definitions and checker. Inspect the recipe
before submitting. It checks the staged sources and starts LAMMPS with the
image Python and the mounted site-packages. The host interpreter symlink
under `/oracle/bin` does not resolve in the image.

```bash
T=$(dirname "$E")/run.sPAoyt3I
J=$R/autodev-capability/verify-wca-cuda-${E##*.}
mkdir "$J"
cp "$T"/{run.sh,clients.cmake,check_matrix.py} "$E"/{commit,lammps.jsonl} "$J/"
sed -i 's/JOBS=16/CTEST_J=64/
  /^LD_LIBRARY_PATH=/s/ PYTHONPATH=/\nPYTHONPATH=/
  s/^LD_LIBRARY_PATH=/export LD_LIBRARY_PATH=/' "$J/run.sh"
test "$(git rev-parse HEAD)" = "$(cat "$E/commit")"
git diff --quiet HEAD
git ls-files -z | xargs -0 sha256sum > "$J/checksums"
cat "$J/run.sh"
label=autodev-verify-wca-cuda-${J##*-}
tack compute submit --label "$label" --request-key "$label" --project-root "$J" \
  --image harbor.will/personal-lijichen/molq-atomiverse-devbox@sha256:f5721c246b0c523743dc286041dc283ce7bce9a675284d01c26a1edf69e96eae \
  --gpus 1 --cpus 32 --memory-gib 96 --time-limit 7200 \
  --mount "$PWD:/src" --mount "$J:/job" --mount "$R/atv-deps-next:/deps" \
  --mount "$R/oracles/lammps:/oracle" --json -- bash /job/run.sh > "$J/job.json"
```

Resume a queued job from its saved receipt. The job uses all available build workers,
checks FP64 and dynamic libraries, runs the PairWCA CUDA unit and drives
`cpu_pairs` and `gpu_pairs` without arguments. Both use the public Evaluate
driver. Require 110 records per comparison. The WCA benchmark times both
devices in the same job. Keep raw output because CUDA warnings can share
stdout with JSON.

```bash
read -r id run < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["id"],d["ref"]["run_id"])' "$J/job.json")
tack compute wait "$id" --timeout 7200 | tee "$E/wait"
cp "$J"/{job.json,run.sh,checksums,clients.cmake,check_matrix.py} "$E/"
cp -aT "$J/.molq/jobs/$run" "$E/gpu"
for table in cpu-errors gpu-errors parity; do
  test "$(wc -l < "$E/gpu/$table.jsonl")" -eq 110
done
test -s "$E/gpu/results.json"
```

The job removes its private build on exit. Preserve the run directory.
For an optional Python comparison, use `python_accuracy.py` from the archived
matrix directory `$D` in a separate job.
Build `_atomiverse` with `/opt/atv-venv/bin` first on PATH.
From `/src-copy` in the job, run

```bash
cp /tmp/b/_atomiverse*.so python/src/atomiverse/
export PYTHONPATH=/src-copy/python/src:/deps/python
/opt/atv-venv/bin/python /job/python_accuracy.py
```

The script compares energy and forces for 28 combinations of style,
driver and device. Use the C++ records for virials and soft derivatives.

## Evidence

For the CPU spot check, keep the commit, build and doctor logs, pin output, raw arrays and relative errors
in $E. Save the exact input and commands with them.

```bash
mkdir -p "$E/inputs/radial"
cp tools/lammps_oracle/inputs/radial/in.{dimer,fene} "$E/inputs/radial/"
cp tools/lammps_oracle/pin_radial.py "$S"/{pairs.cpp,pairs.cmake,check.py,SKILL.md} "$E/"
cat "$E/wca-errors.json"
```

Check that a mismatched dimer fails. This exercises the checker without
editing the engine. It does not replace a mutation test for a product change.

```bash
"${slot[@]}" env ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" morse > "$E/control.json"
if "$S/check.py" wca "$E/lammps.jsonl" "$E/control.json" > "$E/control.log" 2>&1
then
  exit 1
fi
grep 'exceeds 1e-8' "$E/control.log"
```

Keep the GPU job ID, device, state, paired timings and raw outputs with the
run. Archive only offline pins under regressions. Follow
[atomiverse-test](../atomiverse-test/SKILL.md) for neighboring unit tests.
Never register this comparison with CTest.

## Cleanup

Remove only the private build created by the successful mkdir in Launch.
The client exits on its own.

```bash
test "$B" = "/tmp/autodev-atv/verify-${E##*.}-cpu"
"${slot[@]}" bash -ec 'find "$1" -depth -delete && test ! -e "$1"' _ "$B"
test -s "$E/wca-errors.json"
test -s "$E/lammps.jsonl"
```

## Helpers

- [pairs.cmake](pairs.cmake) builds [pairs.cpp](pairs.cpp) as
  `"$B/verify_pairs" wca`. It sorts output by tag and exits 2 for unknown styles.
- [check.py](check.py) runs as `"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"`.
  It requires one matching pin, 13 finite values and nonzero references.
  A nonzero exit means verification failed.
