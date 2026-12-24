# Morse pair

[CPU and CUDA state](../../../../docs/roadmap/force-fields.md#2-nonbonded) —
Buckingham / Morse / Born. Check Morse separately from Born.

The [client](../pairs.cpp) calls `ATV::cpu::Evaluate::set_evaluator`
with `ATV::cpu::PairMorse{1.5, 2.0, 1.1, 3.0}`, then builds and runs on a Frame.
For CUDA check for `PairMorse` with the [public entry probe](../SKILL.md#drive).

```bash
style=morse
ATV_LOG_LEVEL=off OMP_NUM_THREADS=1 "$B/verify_pairs" "$style" > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

Compare total energy, both xyz forces in tag order and all six extensive
virials to LAMMPS 20250722 `morse 3` within 1e-8 relative per
component. Require CUDA versus CPU within 1e-9 relative in FP64.
Use the pair style with depth 1.5, inverse length 2 and equilibrium distance 1.1. Shifting at 3 cancels the additive constant in the squared form.
