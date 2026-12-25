# SLLOD, FixAddForce and PPPM

Use the [backend catalogue](../../../../benchmarks/roadmap.toml) in the
product checkout. At `aa2f9226e` it has no dedicated IDs for these three
features. The observations below cover FP64 CPU and RTX 5090 runs against
LAMMPS 20250722 at the indicated revisions.

## Replay saved comparisons

Run from the integration worktree root. The PPPM verifier saved its evidence
under the worker parent. The other two used the integration parent. This
rechecks the SLLOD and AddForce arrays and eight PPPM live snapshots. It
checks the archived verdict for the full PPPM matrix. A fresh matrix needs
both executables and LAMMPS.

```bash
tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 -- bash -s <<'REPLAY'
set -euo pipefail
E=../.tack-autodev-evidence/atomiverse-capability
D=$E/sllod-proof/verify-84d68b141
A=$E/cuda-addforce/verify718573e2
P=../.tack-worktrees/.tack-autodev-evidence/atomiverse-capability/pppm-proof/verify-0459a3660
G=$D/review-84d68b141-double/gpu
python3 -B "$D/check.py" regressions/dynamics/sllod/lammps.jsonl "$G/cpu.jsonl" "$G/cuda.jsonl" &
s=$!
python3 -B "$A/check.py" regressions/md/addforce/lammps.jsonl "$A/gpu/cpu.jsonl" &
c=$!
python3 -B "$A/check.py" regressions/md/addforce/lammps.jsonl "$A/gpu/gpu.jsonl" &
g=$!
python3 -B "$A/parity.py" "$A/gpu/cpu.jsonl" "$A/gpu/gpu.jsonl" &
a=$!
python3 -B "$P/live.py" "$P/gpu" &
p=$!
cmp "$P/replay-lammps-20250722.jsonl" regressions/longrange/pppm/lammps-20250722.jsonl
grep -Fx 'failures 0 []' "$P/gpu/parity"
wait "$s"
wait "$c"
wait "$g"
wait "$a"
wait "$p"
REPLAY
```

For fresh GPU runs use the [submission and cleanup procedure](../SKILL.md#fresh-fp64-comparison)
with the feature's own recipe below. Use a new job directory, commit and
source checksums. Keep the original evidence intact. Preserve raw stdout
and extract lines starting with `{` for the SLLOD and FixAddForce checkers.

## SLLOD xy shear

At `84d68b141`, `regressions/dynamics/sllod/client.cpp` attaches
`NvtSllod` to `md::MD` in LJ units. Use `$D/device.cmake` and
`$D/review-84d68b141-double/run.sh`. Compile the client as CUDA to enable
both arguments.

- `sllod_client cpu` produced 72 matching states in `$G/cpu.jsonl`.
- `sllod_client cuda` produced 32 matching shifted states in
  `$G/cuda.jsonl`. All 32 matched CPU, including exact image counters.

The cases cover both signs, half-tilt ties and coincident crossings and
flips. The paired CPU runs rebuild every step. A crossing during neighbor
list reuse followed by a flip on the next step remains outside this proof.

## FixAddForce

At `718573e2e`, `regressions/md/addforce/addforce.cpp` registers the fix
at order 100 on `evaluate::Phase::evaluate` for Evaluate and
`md::Phase::post_force` for VelocityVerlet MD. Use metal units. Follow
`$A/run.sh` and `$A/clients.cmake` with its `md_timing` directory.
Define `ADDFORCE_CUDA` for the CUDA translation unit. Run both targets
without arguments.

- `cpu_pull` matched 18 rows in `$A/gpu/cpu.jsonl`.
- `gpu_pull` matched 18 rows in `$A/gpu/gpu.jsonl` and CPU, including
  the bias energy from unwrapped coordinates. See `$A/gpu/mutant.log`
  for the rejected image mutation.

## Single-rank PPPM

At `0459a3660`, `regressions/longrange/pppm/pppm-proof.cpp` combines
`CoulLong` with `KSpacePPPM` using the solver's alpha. Read the effective
mesh from continuing MD because Evaluate releases it. Both clients read
stdin. Use `$P/clients.cmake` and `$P/run.sh` with KSpace enabled and
the staged FFTW headers and static library. In the job output directory,
with the recipe's oracle and pin module paths exported, run

```bash
python /job/check.py /tmp/b /src-copy/regressions/longrange/pppm/lammps-20250722.jsonl cpu gpu
python /job/live.py .
```

- `cpu_pppm` matched all 70 cases across orders 3–7. See
  `$P/gpu/cpu-{eval,md,fresh}.out`.
- `gpu_pppm` matched the same cases and CPU, including effective grids
  and live-cell updates. See `$P/gpu/gpu-{eval,md,fresh}.out` and
  `$P/gpu/parity`.
