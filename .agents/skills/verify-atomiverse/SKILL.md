---
name: verify-atomiverse
description: Verify radial and screened pairs through Evaluate and SHAKE through MD on CPU and CUDA with offline LAMMPS evidence.
---

# Verify Atomiverse

Start with [the feature map](features/README.md). For screened LJ or SHAKE,
follow [the paired replays](features/paired.md) from the product checkout.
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
Keep the same Bash shell through Cleanup.

```bash
set -euo pipefail
R=$(realpath ../../../tack-runs)
S=$(realpath "${S:-../atv-verification/.agents/skills/verify-atomiverse}")
test -x "$S/check.py"
mkdir -p ../.tack-autodev-evidence/atomiverse-capability/verifier
E=$(mktemp -d ../.tack-autodev-evidence/atomiverse-capability/verifier/run.XXXXXXXX)
E=$(realpath "$E")
B=$R/autodev-capability/build/verify-${E##*.}-cpu
git rev-parse HEAD > "$E/commit"
export JOBS=16 ATV_TEST_TIMEOUT=10 CARGO_HOME_OVERRIDE="$B/cargo"
mkdir -p "${B%/*}"
mkdir "$B"
echo "$E"
tack autodev slot --slots 4 -- "$R/atv-deps/build.sh" "$PWD" "$B" verify_pairs "" -DATV_BUILD_CUDA=OFF \
  -DATV_BUILD_{MD,MC,PATH,VIB,MINIMIZER,SEMIEMPIRICAL,ANALYSIS,IO}=OFF \
  -DCMAKE_PROJECT_Atomiverse_INCLUDE="$S/pairs.cmake" > "$E/build.log" 2>&1
test -x "$B/verify_pairs"
```

## Doctor

Check dynamic dependencies and FP64 storage and arithmetic before running.

```bash
ldd "$B/verify_pairs" | tee "$E/doctor.log"
! grep -q 'not found' "$E/doctor.log" || exit 1
grep -Fx 'ATV_REAL_STORAGE:STRING=double' "$B/CMakeCache.txt"
grep -Fx 'ATV_REAL_WORK:STRING=double' "$B/CMakeCache.txt"
```

## Drive

Generate the external reference once. The script checks LAMMPS 20250722
and reads both `in.dimer` and `in.fene` under `tools/lammps_oracle/inputs/radial/`.

```bash
tack autodev slot --slots 4 -- env LD_LIBRARY_PATH="$R/oracles/lammps"/lib \
  "$R/oracles/lammps"/bin/python tools/lammps_oracle/pin_radial.py > "$E/lammps.jsonl"
```

**CPU** — Run the public `ATV::cpu::Evaluate::run(Frame&)` client. Logging
shares stdout with JSON. Keep it off. Run WCA first, then use the other map
commands in the same shell if needed.

```bash
style=wca
tack autodev slot --slots 4 -- env ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" "$style" > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

## Radial matrix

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

For a fresh run, use a new Tack job directory. Generate fresh pins with the
Drive command into the new directory. Stage `clients.cmake`, `check_matrix.py`
and `python_accuracy.py` from `$D` alongside them. Follow the build and drive
commands in `$D/run.sh` with the current commit and source checksums.
Use the RTX 5090 (sm_120) and build `cpu_pairs` and `gpu_pairs` in FP64.
The CMake include compiles the client as C++20 and CUDA C++20 with
`RADIAL_CUDA` for CUDA. Run both without arguments. Keep raw stdout and
extract lines starting with `{` for the three checks above. CUDA warnings can
share stdout even with `ATV_LOG_LEVEL=off`. Require all 110 records.

For Python, build `_atomiverse` with `/opt/atv-venv/bin` first on PATH.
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
tack autodev slot --slots 4 -- env ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" morse > "$E/control.json"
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
test "$B" = "$R/autodev-capability/build/verify-${E##*.}-cpu"
find "$B" -depth -delete
test ! -e "$B"
test -s "$E/wca-errors.json"
test -s "$E/lammps.jsonl"
```

## Helpers

- [pairs.cmake](pairs.cmake) builds [pairs.cpp](pairs.cpp) as
  `"$B/verify_pairs" wca`. It sorts output by tag and exits 2 for unknown styles.
- [check.py](check.py) runs as `"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"`.
  It requires one matching pin, 13 finite values and nonzero references.
  A nonzero exit means verification failed.
