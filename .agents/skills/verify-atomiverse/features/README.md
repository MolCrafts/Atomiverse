# CPU and CUDA feature map

See [freeze, deformation, restraints, minimization and D3(0)](public-replays.md)
for public drivers and paired evidence.

See [Python Evaluate mirrors and LJ cutoff shifts](evaluate.md) for both backends.

See [torsions and impropers](torsions.md) for four-atom Evaluate and MD checks.

See [SLLOD, FixAddForce and PPPM](drivers.md) for public driver commands,
backend evidence and saved comparisons.

See [screened LJ and SHAKE](paired.md) for the CPU and CUDA entry points,
archived comparisons and build requirements.

## Group A short-range pairs

[Backend states](../../../../benchmarks/roadmap.toml) belong to the product
catalogue. At integration commit `93937b13b` it has no radial IDs. The GAFF
parameterization entry does not describe pair evaluation. Read the
[nonbonded rows](../../../../docs/roadmap/force-fields.md#2-nonbonded) and
`regressions/forcefield/radial/REFERENCE.md` in the product checkout for the
tested scope and printed LAMMPS 20250722 values.

## Public entry points

Use the [radial matrix](../SKILL.md#radial-matrix) for every row.
The linked spot checks exercise one CPU dimer each.

| Record | C++ evaluator in either backend | Python evaluator |
| --- | --- | --- |
| [wca](wca.md) | `PairWCA` | `WCA` |
| [yukawa](yukawa.md) | `PairYukawa` | `Yukawa` |
| buck | `PairBuck` | `Buck` |
| [morse](morse.md) | `PairMorse` | `Morse` |
| fene-wca | `PairWCA` and `BondFene` | `WCA` and `Fene` |
| lj-soft | `PairLJSoft` | `LJSoft` |
| coul-soft | `PairCoulSoft` | `CoulSoft` |

The product client `regressions/forcefield/radial/pairs.cpp` attaches the
pair by `set_evaluator_ref`, adds the bond where needed, builds once and
calls `Evaluate::run(Frame&)` with fresh Frames. Include bonded WCA exactly
once. Use metal units and explicit charges for soft Coulomb and LJ units
elsewhere. Python takes `lambda_` at construction. C++ exposes
`dU_dlambda()` on the pair.

## Evidence

The [replay directory](../SKILL.md#radial-matrix) records product revision
`0cb095462` and its identical integrated tree. Both clients ran in one job.

- CPU `ATV::cpu::Evaluate` passed all 110 records against LAMMPS.
  See `gpu/cpu.jsonl` and `gpu/cpu-errors.jsonl`.
- CUDA `ATV::cuda::Evaluate` passed the same 110 records against LAMMPS
  and CPU on an RTX 5090. See `gpu/gpu.jsonl`, `gpu/gpu-errors.jsonl`
  and `gpu/parity.jsonl`. The altered WCA shift failed in `gpu/control.log`.
- Python `Evaluate.run(frame)` and `MD.run(frame, 0)` passed for all seven
  rows on each device. See `python_accuracy.py` and `gpu/results.json`.
  MD timing tables share this file. Parse lines starting with `{` and keep
  objects with a `driver` field.

Compare energy, tag-ordered xyz forces, six extensive virials and applicable
soft derivatives. Use 1e-8 relative against LAMMPS and 1e-9 for FP64 CUDA
against CPU. Require exact zeros for gated interactions and at most 1e-12
absolute error for other zero references. The 17-copy cases repeat the
force block and scale extensive quantities by 17.
