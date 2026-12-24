---
name: verify-atomiverse
description: Verify short-range pair energies, forces and virials through Atomiverse's public C++ Evaluate driver against offline LAMMPS dimer pins.
---

# Verify Atomiverse

Use [the feature map](features/README.md) for the exact potential and parameters.
This is a one-shot C++ client. The Frame carries input and output. No CLI server,
Python extension or shared port is needed. Use Bash from the verification worktree
root on the Tack host, in one shell with Python 3.10+ and the offline dependencies.
Two instances can run side by side with separate shells and the unique directories below.

## Launch

Build only the client and its dependencies. CMake includes the extra target for
this build alone. A successful launch leaves an executable and prints the evidence
directory. Inspect its build.log on failure.

```bash
set -euo pipefail
R=$(realpath ../../../tack-runs)
S="$PWD/.agents/skills/verify-atomiverse"
mkdir -p ../.tack-autodev-evidence/atomiverse-capability/verifier
E=$(mktemp -d ../.tack-autodev-evidence/atomiverse-capability/verifier/run.XXXXXXXX)
E=$(realpath "$E")
B=$R/autodev-capability/build/verify-${E##*.}-cpu
git rev-parse HEAD > "$E/commit"
export JOBS=24 ATV_TEST_TIMEOUT=10 CARGO_HOME_OVERRIDE="$B/cargo"
mkdir "$B"
echo "$E"
"$R/atv-deps/build.sh" "$PWD" "$B" verify_pairs "" -DATV_BUILD_CUDA=OFF \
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
and reads [in.dimer](../../../tools/lammps_oracle/inputs/radial/in.dimer).

```bash
LD_LIBRARY_PATH="$R/oracles/lammps"/lib \
  "$R/oracles/lammps"/bin/python tools/lammps_oracle/pin_radial.py > "$E/lammps.jsonl"
```

**CPU** — Run the public `ATV::cpu::Evaluate::run(Frame&)` client. Logging
shares stdout with JSON. Keep it off. Run WCA first, then use the other map
commands in the same shell if needed.

```bash
style=wca
ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" "$style" > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

**CUDA** — Check for the actual style before scheduling a device. Inspect the
public headers, tile terms and binding independently.

```bash
git grep -nEi 'wca|yukawa|morse' -- include/atomiverse/cuda/potentials \
  src/cuda/potentials python/src/bindings/bind_cuda.cu || test "$?" = 1
```

With no matching public evaluator, report the CUDA drive as blocked. Never
substitute a CPU result or a different pair style. When a style lands, extend
the client to attach it and a CUDA neighbor list to `ATV::cuda::Evaluate`
and call `run` on the identical host Frame. Run only via Tack on sm_120.
Require componentwise FP64 agreement within 1e-9 relative to CPU and 1e-8
to LAMMPS. CPU proof alone cannot establish parity.

## Evidence

Keep the commit, build and doctor logs, pin output, raw arrays and relative errors
in $E. Save the exact input and commands with them.

```bash
cp tools/lammps_oracle/{inputs/radial/in.dimer,pin_radial.py} "$S"/{pairs.cpp,SKILL.md} "$E/"
cat "$E/wca-errors.json"
```

Check that a mismatched dimer fails. This exercises the checker without
editing the engine. It does not replace a mutation test for a product change.

```bash
ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" morse > "$E/control.json"
if "$S/check.py" wca "$E/lammps.jsonl" "$E/control.json" > "$E/control.log" 2>&1
then
  exit 1
fi
grep 'exceeds 1e-8' "$E/control.log"
```

Keep future GPU job ID, device, state, paired timings and raw outputs with the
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
