# Wilson CUDA negative control

Use [cuda_mutation.py](../cuda_mutation.py) with Python 3.12 on Linux.
This check targets the internal-coordinates checkout at
`614d130bc22658c7b395a1d20babe723186efa97`. It reads the clean checkout's
current HEAD and records the revision. Review the pinned assertion locations
if the tests move. The molecular reference remains in
`regressions/minimizer/internal-coordinates/REFERENCE.md` on that checkout.

## Build and list

Run from the verification checkout on the build machine. Set `CHECKOUT` to
the clean Wilson checkout, `BUILDER` to the offline `cuda_build.sh`, `WORK`
to a fresh absolute scratch directory and `STAGE` to an empty shared
directory. The builder must package the whole build directory at its
absolute path and preserve the Ninja log between invocations.

```bash
set -euo pipefail
skill=.agents/skills/verify-atomiverse
mkdir -p "$WORK" "$STAGE"
export TMPDIR="$WORK"
python3 -B -m unittest discover -s "$skill" -p test_cuda_mutation.py
# On a machine without a driver, use the toolkit stub for listing only.
ln -s "${CUDA_HOME:-/usr/local/cuda}/lib64/stubs/libcuda.so" "$WORK/libcuda.so.1"
LD_LIBRARY_PATH="$WORK:${LD_LIBRARY_PATH:-}" python3 -B "$skill/cuda_mutation.py" \
  build "$CHECKOUT" "$BUILDER" "$WORK" "$STAGE/pair.tar" > "$STAGE/proof.json"
```

Both builds use the same Release FP64 sm_120 target. MD supplies the recorder
linked by the minimizer tests. The helper edits three files in a Git archive.
It checks the two private header consumers, hashes the command graph with
expanded link inputs, checks the production archive member against its object
and requires exactly one rebuild of each affected object, both device links,
the archive and the executable. Listing verifies the six names without
executing kernels. The proof records the flags, hashes and rebuilt outputs.

## Run on one GPU

Mount the stage read-only, use the same absolute `WORK` path and start with
the real driver and runtime libraries on the loader path. Set `RESULT` to a
writable file outside the checkout. Run from the verification checkout.

```bash
set -euo pipefail
tar -xf "$STAGE/pair.tar" -C /
python3 -B .agents/skills/verify-atomiverse/cuda_mutation.py \
  run "$WORK/cuda" "$STAGE/proof.json" | tee "$RESULT"
```

The regression oracle is `PIN` in the helper. The baseline must exit 0 with
six passes. The mutant must exit 1 with all six tests failing at the pinned
expectations for ordered legs, duplicate rows, tangent correction, first
acceptance, singular fragments and restored energy and virial. Repeated
failures at a pinned expectation are allowed. Skips, crashes, missing reports
and unrelated diagnostics fail verification. Only a successful command with
stage `verified` establishes the negative control.

Retain the proof and result as two lines in the evidence JSONL with the
invocations and revisions. After verification remove the disposable scratch
directory and staged package. Keep failed build logs in scratch for diagnosis
until the failure has been recorded.
