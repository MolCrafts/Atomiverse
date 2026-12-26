# Morse pair

[Backend evidence and catalogue](README.md)

After Launch and Doctor, use the pins from Drive. Python calls `MD.run(frame, 0)`.

The [client](../pairs.cpp) calls `ATV::cpu::Evaluate::set_evaluator`
with `ATV::cpu::PairMorse{1.5, 2.0, 1.1, 3.0}`, then builds and runs on a Frame.
For CUDA use the `morse` record in the [radial matrix](../SKILL.md#radial-matrix).

```bash
style=morse
"${py[@]}" "$S/dimer.py" cpu "$style" | grep -E '^\[[-0-9]+[.,]' > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

Compare total energy, both xyz forces in tag order and all six extensive
virials to LAMMPS 20250722 `morse 3` within 1e-8 relative per
component. Require CUDA versus CPU within 1e-9 relative in FP64.
Use the pair style with depth 1.5, inverse length 2 and equilibrium distance 1.1. Shifting at 3 cancels the additive constant in the squared form.
