# GPW net Mulliken DFT+U and SHAKE drift

Use the [product catalogue](../../../../benchmarks/roadmap.toml) at the
integration revision for backend states. Run the commands below from that
worktree. These final checks are under the item worktrees' evidence root.
Their commit files identify the revisions tested before integration.

## GPW net Mulliken DFT+U

Look up `dft.gpw.plus-u` at merge `bef5390d4`. The CPU evidence in
`$G` covers periodic Γ UKS H₃ with PBE and 1 eV on hydrogen s shells.
There is no CUDA replay for this row. Stress and multiple k-points are
outside this comparison.

- Build `atv_periodic_dft` with GPW, HF, PW and BENCHMARKS enabled and
  CUDA disabled. Run `"$B/bin/atv_periodic_dft" < "$G/SZV-net.in"` in the
  build slot with `ATV_LOG_LEVEL=off`. Repeat with DZV and both tight inputs.
  The participant calls `ATV::cpu::gpw::GpwDft::run` and `forces` on the
  Frame. Both calls solve the SCF, so elapsed time includes two solves.
- To refresh CP2K 2026.2 pins, use `tools/cp2k_oracle/pin_gpw_u.py --output`
  with a new path and CP2K's data directory as `CP2K_DATA_DIR`.
  See `accuracy.log` for energy, Hubbard energy, every force component and
  occupations, `drive.log` for controls and `reject.log` for the mutation.
  The earlier `981ce6251` directory identifies a pin base.

## SHAKE with Nosé–Hoover NVT and MTK NPT

At merge `1909d0ade` the catalogue has no dedicated SHAKE drift ID. Use
`$H` for the CPU and RTX 5090 evidence. The [NVE and CSVR replay](paired.md#cuda-shake-tolerance)
uses the same client with different arguments.

- Build `regressions/dynamics/shake-csvr/client.cpp` with
  `-DCMAKE_PROJECT_Atomiverse_INCLUDE="$(realpath "$H/client.cmake")"`.
  For each of `cpu` and `cuda`, run `shake_client "$dev" nh` and
  `shake_client "$dev" nh-continuous` with `dev` set to that backend.
  Both use public `md::MD`, `FixShake` and `NoseHooverNH`.
  The first produces 606 samples and the second six uninterrupted endpoints.
- Regenerate `pins` with `tools/lammps_oracle/pin_shake.py --nh` using
  LAMMPS 20250722. Omitting `--nh` selects NVE. Compare initial energy,
  forces, virials and the six peak drift bounds against LAMMPS. Later raw
  trajectory differences are diagnostic because Atomiverse repairs the
  constrained drift. FP64 CPU/CUDA parity applies throughout.
- See `job-cpu.report`, `job-cuda.report`, `reaction-{cpu,cuda}.log` and
  `report` for drift, reactions, image crossings and the step 83 force.
  The three precision logs cover unit checks. The completed job receipt
  is in `job.json` and `wait`.

## Replay saved comparisons

Use Bash. The GPW checker writes JSON beside itself, so run a temporary
copy. The expected Hubbard energy rejection confirms the negative control.
The SHAKE checker needs `pins` in its working directory. This replays the
saved FP64 comparison without launching a GPU job.

```bash
set -euo pipefail
A=../.tack-worktrees/.tack-autodev-evidence/atomiverse-capability
G=$A/gpw-u/final
H=$A/shake-nose-hoover-drift/final/9068dc702
cat "$G/commit" "$H/commit"
tack autodev slot --cluster testbox --cpus 8 --memory-gib 32 -- bash -euc '
  T=$(mktemp -d)
  trap "rm -rf -- \"$T\"" EXIT
  cp "$1"/{compare.py,pins.json,SZV-net,SZV-tight,DZV-net,DZV-tight,mutant} "$T/"
  export PYTHONPATH=$PWD
  P=/mdata/lijichen/tack-runs/oracles/electronic/bin/python
  "$P" -B "$T/compare.py" &
  gpw=$!
  (cd "$2" && python3 -B compare.py gpu/cpu gpu/cpu gpu/end-cpu > "$T/cpu" &&
    cmp "$T/cpu" job-cpu.report &&
    python3 -B compare.py gpu/cpu gpu/cuda gpu/end-cuda > "$T/report" &&
    cmp "$T/report" job-cuda.report) &
  shake=$!
  wait "$gpw"
  wait "$shake"
  if "$P" -B "$T/compare.py" mutant > "$T/reject" 2>&1; then exit 1; fi
  grep "AssertionError: EU exceeds limit" "$T/reject"
' _ "$G" "$H"
```
