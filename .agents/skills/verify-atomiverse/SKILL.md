---
name: verify-atomiverse
description: Verify Atomiverse CPU and CUDA behavior through public drivers and charge fits. Use for minimizer control, MK and CHELPG ESP fitting, weighted CHARMM 1–4 interactions, open-shell UMP2 energies, or through-g RHF integrals and gradients.
---

# Verify Atomiverse

Read the selected case's REFERENCE.md before measuring. The minimizer
clients in [clients.cmake](clients.cmake) use these cases.

| Target | Case |
| --- | --- |
| `verify_fire` | [FIRE](../../../regressions/minimizer/fire-quadratic/REFERENCE.md) |
| `verify_fr` | [Fletcher–Reeves](../../../regressions/minimizer/fr-cg/REFERENCE.md) |
| `verify_fixed` | [Fixed atom](../../../regressions/minimizer/fixed-atom/REFERENCE.md) |

The following Bash session proves FIRE on CPU. Each client
builds a fresh Frame from embedded inputs and exits. Independent runs can
share a checkout with separate output and build paths. No server is involved.

## Launch

Start at the clean verification worktree root in Bash with CMake, Ninja,
a C++20 compiler, OpenBLAS, jq and the shared offline dependencies.
Run the CPU blocks in order in one shell. The build log stays in scratch.
A successful launch links all three clients.

```bash
set -euo pipefail
skill="$PWD/.agents/skills/verify-atomiverse"
base=/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-approved-decisions/verifier
mkdir -p "$base" /tmp/tack-work/atomiverse-approved-decisions/verifier
build=$(mktemp -d /tmp/tack-work/atomiverse-approved-decisions/verifier/cpu-XXXXXXXX)
deps=/mdata/lijichen/molcrafts/Atomiverse/.tack/deps
flags=(-DATV_BUILD_MINIMIZER=ON -DATV_BUILD_MD=OFF -DATV_BUILD_MC=OFF
       -DATV_BUILD_VIB=OFF -DATV_BUILD_PATH=OFF -DATV_BUILD_SEMIEMPIRICAL=OFF
       -DCMAKE_PROJECT_Atomiverse_INCLUDE="$skill/clients.cmake")
targets="verify_fire verify_fr verify_fixed"
TMPDIR="$build" CCACHE_DIR="$build/ccache" CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 \
  "$deps/build.sh" "$PWD" "$build" "$targets" '' -DATV_BUILD_CUDA=OFF "${flags[@]}" > "$build/build.log" 2>&1 || { tail -40 "$build/build.log"; exit 1; }
test -x "$build/verify_fire"
```

## Doctor

Check the linked client without starting a simulation. For a different
case, substitute its target from the table above.

```bash
export LD_LIBRARY_PATH="$deps/rust/lib:${LD_LIBRARY_PATH:-}"
ldd "$build/verify_fire" | tee "$build/doctor.log"
if grep -q 'not found' "$build/doctor.log"; then exit 1; fi
```

## Drive

The CPU replay calls `ATV::cpu::minimizer::Minimize::run`. Keep pipefail
enabled. A printed energy alone cannot establish that later checks passed.

```bash
OMP_NUM_THREADS=2 "$build/verify_fire" 2>&1 | tee "$build/fire.log"
grep -Fx 'cap=0 budget=4 moves=2 E=0.390625 reason=force_converged' "$build/fire.log"
```

For CUDA use the [GPU instructions](#helpers) below. The same replay calls
`ATV::cuda::minimizer::Minimize::run` when built with FIRE_CUDA.

## Evidence

Record the revision, invocation, dependency check and complete client
output. Resolve input.json and REFERENCE.md from the recorded case at that
revision. For another feature substitute its target, case and log.

```bash
evidence="$base/${build##*/}.jsonl"
jq -cn --arg commit "$(git rev-parse HEAD)" --rawfile doctor "$build/doctor.log" \
  --rawfile output "$build/fire.log" --arg command "OMP_NUM_THREADS=2 $build/verify_fire" \
  '{commit:$commit,backend:"cpu",case:"regressions/minimizer/fire-quadratic",
    command:$command,doctor:$doctor,output:$output}' > "$evidence"
```

## Cleanup

Remove only this run's temporary build and check the retained record.

```bash
[[ $build == /tmp/tack-work/atomiverse-approved-decisions/verifier/cpu-???????? ]]
rm -rf -- "$build"
jq -e '.output | length > 0' "$evidence"
printf '%s\n' "$evidence"
```

## Helpers

Launch invokes the shared executable build.sh.
[clients.cmake](clients.cmake) adds standalone clients through CMake's
project include hook without registering tests. For unit checks see
[atomiverse-test](../atomiverse-test/SKILL.md). For Python see
`python/tests/test_minimizer.py` and `Minimize.run(frame, 1)`.

For an authorized GPU item keep its checkout unchanged. Use the Launch
variables in the testbox build command, with the skill available at
`$skill`. Stage the archive under the main checkout's shared scratch.

```bash
gpu="${build/cpu-/cuda-}"
stage="/mdata/lijichen/molcrafts/Atomiverse/.tack/tmp/verifier/${gpu##*/}"
mkdir -p "$stage"
"$deps/cuda_build.sh" "$PWD" "$gpu" "$stage/clients.tar" \
  "$targets" -DATV_CUDA_PREC_MODE=double "${flags[@]}"
printf '%s\n' "$gpu" > "$stage/gpu-path"
```

Mount the stage directory at /job and the dependency directory at /deps
read-only. Include this block in the item's single GPU job.

```bash
set -euo pipefail
gpu=$(cat /job/gpu-path)
tar -xf /job/clients.tar -C /
export LD_LIBRARY_PATH=/deps/rust/lib:${LD_LIBRARY_PATH:-}
nvidia-smi -L
ldd "$gpu/verify_fire"
"$gpu/verify_fire" 2>&1 | tee fire-cuda.log
grep -Fx 'cap=0 budget=4 moves=2 E=0.390625 reason=force_converged' fire-cuda.log
```

### Check the command before submission

On the CPU host, keep the item's single-unit JSON spec in `job` with a
`null` command placeholder. Keep its mounts, working directory, resources
and scheduling unchanged. Set `project_root` to the main checkout's
`.tack` directory and reuse the item's `request_key` for submission.

For Bash, feed the complete UTF-8 payload to this block on stdin. Use
`printf '%s' "$script"` for text already in a variable. Feed raw input
directly from its producer when checking for NUL or preserving trailing
newlines. Bash variables cannot store NUL and command substitution strips
trailing newlines. Only capture the encoded JSON.

```bash
set -euo pipefail
command=$(base64 -w0 | jq -Rsec '
  @base64d |
  if length == 0 or index("\u0000") != null then error("empty or NUL-containing Bash script")
  elif length <= 4096 then {kind:"argv",argv:["bash","-c",.]}
  elif length > 524288 then error("molq script exceeds schema limit")
  elif utf8bytelength + 1 > 131072 then error("script exceeds Linux argument limit")
  else {kind:"script",text:.} end')
```

GNU base64 keeps multibyte characters intact across jq 1.7 raw input
buffer boundaries. Decode before counting Unicode characters or checking
for NUL. Molq’s shell form has the same 4,096-character
limit as one argument. Molq accepts up to 524,288 characters in script
form, but passes the entire script as one argument to `bash -c`. On the
Linux execution host with 4 KiB pages, that argument can occupy at most
131,072 bytes (32 pages), including the terminating NUL.

For any other command, use this block **instead** with one JSON argument
array on stdin. Keep argument boundaries intact and reject invalid arrays
without turning them into shell text.

```bash
set -euo pipefail
command=$(jq -sec '
  if length == 1 and (.[0] | type == "array" and (length >= 1 and length <= 4096)
      and all(.[]; type == "string" and length <= 4096 and index("\u0000") == null))
  then {kind:"argv",argv:.[0]}
  else error("invalid molq argv") end')
```

In the same shell, pipe the encoded command into jq so a long payload
never becomes a local command-line argument. Preview the complete spec
and submit once only after a successful preview and authorization.

```bash
spec=$(printf '%s' "$command" | jq -ec --argjson job "$job" '
  . as $command | $job | .execution.units[0].command = $command')
printf '%s' "$spec" | molq job preview lavas-gpu --project-root "$project_root" --spec @- &&
  printf '%s' "$spec" | molq job submit lavas-gpu --project-root "$project_root" \
    --request-key "$request_key" --spec @-
```

Keep the job ID, GPU model, precision and results with the CPU evidence.
Check FP64 energies, forces and virials componentwise at 1e-9 relative,
with exact zeros. Resident control also needs a device loop review and
checks of custom criteria, rollback and the first stop index.

After the job exits and evidence is saved, clean up on testbox.

```bash
[[ $gpu == /tmp/tack-work/atomiverse-approved-decisions/verifier/cuda-???????? ]]
rm -rf -- "$gpu"
rm -- "$stage/clients.tar" "$stage/gpu-path"
rmdir "$stage"
```
