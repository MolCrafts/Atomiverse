# Screened LJ and SHAKE

Consult the product [backend catalogue](../../../../benchmarks/roadmap.toml).
At `c46df723c` it has no dedicated ID for either check. The evidence below
covers only the named clients. Run from the integration worktree root.

## Replay saved comparisons

The directory name identifies the wave base. Read the two commit files
for the integrated revisions. Use the oracle interpreter for NumPy.

```bash
set -euo pipefail
E=../.tack-autodev-evidence/atomiverse-capability
D=$E/wave1-93937b13b
H=$E/cuda-shake-tolerance/final/gpu
P=/mdata/lijichen/tack-runs/oracles/lammps/bin/python
cat "$D/screened-walk-list.commit" "$D/cuda-shake-tolerance.commit"
cmp "$D/oracle.json" regressions/forcefield/pcff-nemd/screened_walk.json
"$P" -B "$E/screened-walk-list/check.py" "$D/paired" cpu gpu | cmp - "$D/paired/results.json"
"$P" -B "$H/check_control.py" "$H/lammps-shake.jsonl" "$D/shake/cpu.jsonl" "$D/shake/cuda.jsonl"
```

The screened checker reads the product pin from the working directory.
The SHAKE checker reads the four saved LAMMPS records. Both exit nonzero
on disagreement. The replay uses saved arrays and needs no GPU.

## screened-walk-list

Head `dcf6eaa8b` merged at `dc7a63a64`. In
`regressions/forcefield/pcff-nemd/screened_walk.cpp`, use LJ units and
attach either `PairLJCutCoulLong` (shift off) or `PairLJClass2CoulLong`
alongside `KSpaceEwald`. Run the client without arguments.

- CPU `ATV::cpu::Evaluate::run` produced `paired/cpu.jsonl`.
- CUDA `ATV::cuda::Evaluate::run` produced `paired/gpu.jsonl` on RTX 5090.
- `paired/results.json` compares both styles against LAMMPS 20250722
  and each other. It includes ordinary and scaled weights and their
  difference for energy, twelve force components and six virials.

For fresh data, follow the adjacent `REFERENCE.md` and regenerate pins
with `tools/lammps_oracle/pin_screened_walk.py`. Enable CLASS2 and KSPACE,
supply FFTW3 headers and library, and compile the CUDA client with
`SCREENED_CUDA`. Save the JSON lines from each client under the filenames
above. For a separate LAMMPS melt timing in a job, check that the oracle
can instantiate LAMMPS before building. Its MPI runtime needs `libmpi.so.12`.

## cuda-shake-tolerance

Head `37ac6c4bc` merged at `c46df723c`. Build
`regressions/dynamics/shake-csvr/client.cpp` with `$H/client.cmake` via
`CMAKE_PROJECT_Atomiverse_INCLUDE`. Follow the adjacent `REFERENCE.md`
and regenerate pins with `tools/lammps_oracle/pin_shake.py`.

- CPU `shake_client cpu` and CUDA `shake_client cuda` run the respective
  `md::MD` drivers with Verlet and `FixShake`. See `shake/cpu.jsonl` and
  `shake/cuda.jsonl` for the direct and periodic-image cases at steps 0
  and 10. LAMMPS checks energy and forces in NVE. The FP64 backend
  comparison also checks virials. Coordinate errors are diagnostic.
- For the separate Python CSVR check, run `public.py drive` from the
  staged copy of `$H/public.py` after the Python preflight. It uses
  `MD(device=..., units="metal")`, `FixShake.constrain_bond(1, 1.09)`
  and `set_observer`. Both devices kept the sampled bond error below
  5.34e-9 Å. See `shake/results.json` for records with `means` and
  `lengths`. Timing tables also appear in `shake/drive.log` with logging
  off. Preserve raw output and extract lines starting with `{`.
- `precision/stdout` covers mixed and single precision unit checks.
  Single precision rejects the requested 1e-8 tolerance.

For either shared-code check, keep logging enabled for the complete
CPU `atv_tests` run with `-DATV_BUILD_CLASS2=ON -DATV_BUILD_KSPACE=ON`.
Unfiltered CTest
also expects the separately built CLI executables.
