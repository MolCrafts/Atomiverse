# Yukawa pair

[Backend evidence and catalogue](README.md)

After Launch and Doctor, use the pins from Drive. Python calls `MD.run(frame, 0)`.

The [client](../pairs.cpp) calls `ATV::cpu::Evaluate::set_evaluator`
with `ATV::cpu::PairYukawa{2.0, 0.8, 3.0}`, then builds and runs on a Frame.
For CUDA use the `yukawa` record in the [radial matrix](../SKILL.md#radial-matrix).

```bash
style=yukawa
"${py[@]}" "$S/dimer.py" cpu "$style" | grep -E '^\[[-0-9]+[.,]' > "$E/$style.json"
"$S/check.py" "$style" "$E/lammps.jsonl" "$E/$style.json" | tee "$E/$style-errors.json"
```

Compare total energy, both xyz forces in tag order and all six extensive
virials to LAMMPS 20250722 `yukawa 0.8 3` within 1e-8 relative per
component. Require CUDA versus CPU within 1e-9 relative in FP64.
The amplitude is 2. The screening constant is 0.8. This style needs no atom charges.
