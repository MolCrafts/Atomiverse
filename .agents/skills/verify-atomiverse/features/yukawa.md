# Yukawa pair

[CPU and CUDA state](../../../../docs/roadmap/force-fields.md#2-nonbonded) —
WCA / Yukawa / DPD / FENE+WCA.

The [client](../pairs.cpp) calls `ATV::cpu::Evaluate::set_evaluator`
with `ATV::cpu::PairYukawa{2.0, 0.8, 3.0}`, then builds and runs on a Frame.
For CUDA check for `PairYukawa` with the [public entry probe](../SKILL.md#drive).

```bash
style=yukawa
ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" "$style" > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

Compare total energy, both xyz forces in tag order and all six extensive
virials to LAMMPS 20250722 `yukawa 0.8 3` within 1e-8 relative per
component. Require CUDA versus CPU within 1e-9 relative in FP64.
The amplitude is 2. The screening constant is 0.8. This style needs no atom charges.
