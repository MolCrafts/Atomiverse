---
name: verify-atomiverse
description: Check public Atomiverse MD on CPU against LAMMPS radial pins and locate paired CPU and CUDA evidence for other drivers.
---

# Verify Atomiverse

Start with the [feature map](features/README.md). For a local smoke check,
run the Bash blocks in order from the verification worktree in one shell.
This verifies the installed contents of the local MolCI wheels. Their source
revision may differ from the checkout. Never use this as branch acceptance.
The older job commands in linked replay notes are historical only.

## Resuming a capability check

Before any build, oracle run, timing or job submission, check the
[public API prerequisites](features/public-api-prerequisites.md) against the
current product branch and latest owner decisions. Record the handoff even
when a required decision stops the replay. Launch below is only a wheel smoke check.

## Verifying the prerequisite procedure itself

Run the [read-only replay](features/public-api-prerequisites.md#read-only-replay)
and its decision controls. Report each product hold separately from the
result of checking the procedure.

Deliver skill changes on `autodev/verification` only. Record the committed
skill SHA and the replay outcome. Do not queue a dev merge or retry a merge
that excluded this directory. For documentation alone, the scoped check
after committing is

```sh
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
git rev-parse HEAD
TACK_BASE=dev "$R/.tack/deps/merge.sh" check
```

For a CPU build required by the tooling task, submit the following from the
verification worktree on testbox, with `slug` set to the tooling item's name.

```sh
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
git rev-parse HEAD
CTEST_J=64 "$R/.tack/deps/build.sh" "$PWD" \
  "/tmp/tack-work/atomiverse/${slug:?}/cpu" atv_tests affected -DATV_BUILD_CUDA=OFF
```

Report the verification SHA, build command, job ID, exit status and affected
test count separately from the handoff decisions. A skill-only change can
reach zero CTest files. Confirm the target built before reporting CPU success.
Keep the product holds in force.

## Launch

Use the paired CPython 3.12 Linux wheels from the main checkout. A private
extraction per shell lets runs share the wheels without installing anything.
Keep the printed evidence path. Missing wheels or import errors stop the check.

```bash
set -euo pipefail
S=$PWD/.agents/skills/verify-atomiverse
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
P=$R/.venv/bin/python
W=$R/build/molci
D=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/verifier
T=/tmp/tack-work/atomiverse/verifier
mkdir -p "$D" "$T"
E=$(mktemp -d "$D/run.XXXXXXXX")
echo "$E"
B=$(mktemp -d "$T/wheel.XXXXXXXX")
wheels=("$W"/native/dist/atomiverse-*.whl "$W"/molpy/dist/molcrafts_molpy-*.whl)
test "${#wheels[@]}" = 2
sha256sum "${wheels[@]}" > "$E/wheels.sha256"
for wheel in "${wheels[@]}"; do unzip -q "$wheel" -d "$B"; done
py=(env PYTHONPATH="$B" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$P" -B -s)
"${py[@]}" -c 'import atomiverse, molpy; print(atomiverse.__file__, molpy.__file__)'
```

## Doctor

Check both module paths, the public CPU driver, the linked libraries and
the companion build's precision. Keep capsule validation enabled. A mismatch
during Drive means the two wheels must be replaced as a pair.

```bash
(
  grep -Fx 'ATV_REAL_STORAGE:STRING=double' "$W/native/cmake/CMakeCache.txt"
  grep -Fx 'ATV_REAL_WORK:STRING=double' "$W/native/cmake/CMakeCache.txt"
  "${py[@]}" -c 'import atomiverse, molpy, sys
from pathlib import Path
from atomiverse.md import MD
for module in (atomiverse, molpy):
    assert Path(module.__file__).is_relative_to(sys.argv[1])
print(MD(device="cpu", units="lj").run)' "$B"
  ldd "$B"/atomiverse/_atomiverse*.so
) | tee "$E/doctor.log"
if grep -q 'not found' "$E/doctor.log"; then exit 1; fi
```

## Drive

Use the single-rank LAMMPS 20250722 records in
[the radial archive](../../../regressions/forcefield/radial/REFERENCE.md).
Zero steps evaluate the initial forces without advancing positions. Keep
logging enabled and select the JSON array by its numeric first element.

```bash
pins=regressions/forcefield/radial/REFERENCE.md
grep -E '^\{"(wca|morse|yukawa)":' "$pins" > "$E/lammps.jsonl"
style=wca
"${py[@]}" "$S/dimer.py" cpu "$style" | grep -E '^\[[-0-9]+[.,]' > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

## Evidence

Record the verifier revision separately from the wheel hashes. Keep the
pin, array, component errors and doctor report. Check that a Morse array
fails specifically at the WCA tolerance.

```bash
git rev-parse HEAD > "$E/verifier-commit"
printf '%s\n' 'dimer.py cpu wca' 'check.py wca lammps.jsonl wca.json' > "$E/commands"
"${py[@]}" "$S/dimer.py" cpu morse | grep -E '^\[[-0-9]+[.,]' > "$E/control.json"
if "$S/check.py" wca "$E/lammps.jsonl" "$E/control.json" > "$E/control.log" 2>&1; then
  exit 1
fi
grep 'exceeds 1e-8' "$E/control.log"
```

## Cleanup

The client exits on its own. Remove only this extraction, leaving builds
and evidence in place.

```bash
[[ $B == "$T"/wheel.???????? ]]
rm -r -- "$B"
test ! -e "$B"
test -s "$E/wca.json"
test -s "$E/wca-errors.json"
"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"
```

## Helpers

- [dimer.py](dimer.py) runs as `"${py[@]}" "$S/dimer.py" cpu wca`.
  It sorts forces by tag and emits energy, six forces and six virials.
- [check.py](check.py) runs as `"$S/check.py" wca "$E/lammps.jsonl" "$E/wca.json"`.
  It requires one matching pin and 13 finite values with nonzero references.
- [pairs.cmake](pairs.cmake) adds the optional [C++ Evaluate client](pairs.cpp)
  via `-DCMAKE_PROJECT_Atomiverse_INCLUDE="$S/pairs.cmake"`. Run
  `./verify_pairs wca` from its build directory.

## Radial matrix

The [archive](../../../regressions/forcefield/radial/REFERENCE.md) defines
all seven styles and the ordering for the 110-record C++ replay. Historical
paired results are indexed in [Evidence](features/README.md#evidence).

### Fresh FP64 comparison

Only in an authorized GPU item, use the item's testbox build via
`.tack/deps/cuda_build.sh` and its single molq GPU job. With the matching
CUDA Python package on that job's PYTHONPATH, run from the product checkout
with S pointing to this skill. Request the virial through the pressure recorder.
Capture the arrays in the job and check them afterwards with check.py against
the same LAMMPS pin and independently against CPU at 1e-9 relative per component
(check.py applies only the 1e-8 LAMMPS gate).

```bash
OMP_NUM_THREADS=1 /opt/atv-venv/bin/python -B "$S/dimer.py" cuda wca
```
