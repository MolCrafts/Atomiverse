# Torsions and impropers

Use the product checkout for [backend states](../../../../benchmarks/roadmap.toml).
At merge `5b5ec8cd7` the catalogue has no separate IDs for these styles.
The [bonded rows](../../../../docs/roadmap/force-fields.md) describe their scope.

## Replay the merged evidence

Run from the integration worktree root on testbox. The checks use saved arrays.
The final command reproduces the summary of the recorded Python errors and
checks that each device and driver has 14 distinct cases.

```bash
set -euo pipefail
E=../.tack-autodev-evidence/atomiverse-capability/cuda-improper-harmonic
D=$E/merge-5b5ec8cd7
F=$D/fp64
cat "$D/commit"
cmp "$F/oracle.jsonl" regressions/forcefield/gaff/four_atom.jsonl
python3 -B "$E/auditb0cdf/check.py" "$F/cpu.jsonl" "$F/oracle.jsonl" > /dev/null
python3 -B "$E/auditb0cdf/check.py" "$F/gpu.jsonl" "$F/oracle.jsonl" > /dev/null
python3 -B "$E/auditb0cdf/check.py" "$F/gpu.jsonl" "$F/cpu.jsonl" > /dev/null
python3 -B "$D/report.py" | cmp - "$D/maxima"
```

- CPU passed 21 comparisons against LAMMPS 20250722 in `fp64/cpu.jsonl`.
- Single-GPU CUDA on RTX 5090 passed the same comparisons in `fp64/gpu.jsonl`
  and matched CPU including all six virial components.
- Both devices passed Python Evaluate and zero-step MD in `public.jsonl`.
  Keep raw stdout. MD timing text can follow a JSON object on the same line,
  so filtering on a leading brace alone can leave invalid JSON.

## Public entry points

The C++ client `regressions/forcefield/gaff/four_atom.cpp` calls each backend's
`Evaluate.set_evaluator` and `run(frame)`. Compare energy, dihedral and improper
subtotals and every force component against the pins from
`tools/lammps_oracle/pin_four_atom.py`. The checker uses relative limits of
1e-8 against LAMMPS and 1e-9 for FP64 parity, with 1e-10 absolute for zero
references. Only the CPU comparison supplies reference virials.

For Python, see `$E/auditb0cdf/fp64/replay.py`. Enable MD even for CUDA
Evaluate because `bind_cuda.cu` registers the torsion setters under
`ATV_HAS_MD`. Use `atomiverse.Evaluate` or `atomiverse.md.MD` with
`device="cpu"` or `device="cuda"` and metal units. Call `set_evaluator(style)`,
then `run(frame)` for Evaluate or `run(frame, 0)` for MD. Sort forces by tag.

- Use the Frame's `dihedrals` block for `DihedralCharmm` with zero 1–4
  weight and `DihedralFourier` with multiple `TorsionTerm` entries per type.
- Use `impropers` for `ImproperCvff` with either sign and `ImproperHarmonic`
  with signed, unwrapped angular displacement. Keep endpoint order and
  convert input angles from degrees to radians.
