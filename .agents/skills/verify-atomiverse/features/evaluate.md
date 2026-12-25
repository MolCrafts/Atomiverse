# Python Evaluate mirrors and LJ cutoff shifts

Consult the product [backend catalogue](../../../../benchmarks/roadmap.toml).
At integration revision `61b0ebd02` neither feature has a dedicated ID.
The evidence below covers FP64 CPU and RTX 5090 against LAMMPS 20250722.

## Replay saved arrays

Run from the integration root. The LJ verifier saved its files under the
worker parent. The mirror report recomputes errors and compares them with
the archived report. It does not enforce tolerances on fresh data.

```bash
tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 -- bash -s <<'REPLAY'
set -euo pipefail
M=../.tack-autodev-evidence/atomiverse-capability/evaluate-ljcut-python/final
L=../.tack-worktrees/.tack-autodev-evidence/atomiverse-capability/cuda-lj-unshifted/bc9c211
G=$L/main
cat "$M/commit" "$L/commit"
cmp "$M/repin.json" regressions/forcefield/evaluate-mirrors/pins.json
python3 -B "$M/errors.py" cuda | cmp - "$M/paired-errors" &
report=$!
python3 -B "$L/check.py" "$G/cpu.jsonl" >/dev/null &
cpu=$!
python3 -B "$L/check.py" "$G/gpu.jsonl" >/dev/null &
gpu=$!
python3 -B "$L/check.py" "$G/gpu.jsonl" "$G/cpu.jsonl" >/dev/null &
parity=$!
wait "$report"
wait "$cpu"
wait "$gpu"
wait "$parity"
REPLAY
```

## Nine Python Evaluate bindings

At `49888ea4e`, CPU Python matched the native CPU driver exactly in
`$M/cpu.jsonl` and `$M/native.jsonl`. The paired CPU and CUDA replay in
`$M/gpu/results.json` passed all 14 records on each device. See
`$M/paired-errors` for the screened difference and component errors.

Use `regressions/forcefield/evaluate-mirrors/REFERENCE.md` for the native
`mirrors` build and `evaluate.py native.jsonl cuda` for both Python devices.
Enable MD and KSPACE with matching molpy and extension builds. The client
constructs `atomiverse.Evaluate(device=device, units=f.meta["units_style"])`,
sets the neighbor list where needed, calls `set_evaluator` for each term
and runs `run(f)`. Supply explicit charges for electrostatics.

The cases cover Born, harmonic bonds and angles, cosine angles, multi-harmonic
dihedrals, FixEfield, LJCutCoulLong, PPPM and PME. Use the client's existing
checks for the altered bond and coarse PME controls. Keep timing-only
Coulomb table settings out of the accuracy replay.

## LJ cutoff shift

At `bc9c21114`, 64 pins plus 28 default-shift cases passed on CPU
(`$G/cpu.jsonl`) and CUDA (`$G/gpu.jsonl`). Python Evaluate and zero-step
MD passed the same 92 cases per backend in `$G/{cpu,cuda}-{eval,md}.jsonl`.
Compare energy, tag-ordered forces and six extensive virials at 1e-8
relative to LAMMPS and 1e-9 between backends. Keep the zero checks in
`$L/check.py`.

For fresh runs, use `$L/clients.cmake` with
`regressions/forcefield/lj-cut/pairs.cpp`. Both Evaluate clients use
`set_evaluator_ref` and `run(frame)`. Select unshifted energy with
`PairLJCut::set_energy_shift(false)` or Python `LJCut(..., energy_shift=False)`.
Omission means shifted. Disable shift before enabling tail corrections.

For Python, stage a working copy of `$L/matrix.py` with `matrix.sh`,
`check.py` and the pins from `tools/lammps_oracle/pin_lj_cut.py`.
Pass `request_stress=True` to `_radial_energy` in that copy when using
the current `python/tests/test_pair_mirrors.py`. CUDA MD needs a pressure
consumer before `run(frame, 0)`. The helper calls
`set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)`.
Evaluate uses `run(frame)` directly.
