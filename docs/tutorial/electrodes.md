# Electrodes

Status tables: [Electrodes roadmap](../roadmap/electrodes.md).

Constant-potential and constant-charge electrodes are **MD Components**, not
a separate driver.

## What problem this solves

An electrode in a classical simulation must hold a prescribed electrostatic
potential (or charge) while the electrolyte and solvent move. That means the
electrode atom charges are unknowns solved each step (or every few steps),
not fixed inputs.

For a globally neutral cell periodic in x and y, follow the
[open-z Ewald example](methods/md-constant-potential.md#open-z-ewald-cell).

## Registering electrodes

For `ConstPotBO`, choose one control per owned Frame `kAtom_type`. Build
rejects absent types and repeated types, including a type registered for
both potential and charge. All atoms of one type share a group. Prescribed
group totals supersede neutrality. Include only applied groups in
`ChargingWork`.

Site membership follows tags across row changes. The default assumes fixed
walls and cell. For moving walls or a changing cell, call
`set_rebuild_matrix_every_step(true)` before building. On CUDA keep the entire Frame
on one GPU without ghosts. See the [mixed-control MD example](methods/md-constant-potential.md#mixed-control)
for registration at `pre_force`.

## Status by topic

| Topic | Roadmap |
| ----- | ------- |
| Const-pot BO / CG / MaZe | [Electrodes §1](../roadmap/electrodes.md#1-charge-solvers) |
| Piston, finite field, D-field | [Electrodes §2](../roadmap/electrodes.md#2-fields-and-mechanics) |
| PIM ⊕ electrode | [Electrodes §3](../roadmap/electrodes.md#3-polarizable-coupling) |
| Observers (Q(t), capacitance, Ψ(z)) | [Electrodes §4](../roadmap/electrodes.md#4-observers) |

Related chapters: [Molecules and environment](molecular-environment.md)
(fields, continuum solvent, QM/MM) and [classical MD](ch10-classical-md.md).

## Practice pointers

- Select electrode groups by Frame type with `bo.add_electrode(type, psi)`.
  See the [mixed-control example](methods/md-constant-potential.md#mixed-control).
- Worked examples and results: the [constant potential](methods/md-constant-potential.md),
  [constant charge](methods/md-constant-charge.md),
  [electrode observables](methods/md-electrode-observables.md) and
  [polarizable models](methods/md-polarizable.md) pages.
- See [Electrodes](../roadmap/electrodes.md) for backend coverage.
