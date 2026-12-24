# Group A short-range pairs

Start with [Launch and Doctor](../SKILL.md#launch) and generate the pins in Drive.
Each feature uses the same oblique dimer to exercise all off-diagonal virials.

- [WCA](wca.md)
- [Yukawa](yukawa.md)
- [Morse](morse.md)

[The capability catalogue](../../../../benchmarks/roadmap.toml) owns backend
state for its IDs. Its forcefield.gaff.parameterization entry concerns assignment
of parameters. None of these styles has a catalogue ID. Follow each linked
Nonbonded row for both backend columns and check the named evaluator in source.
A grouped cell may describe another style. The external pin here covers one
geometry only.

For CUDA, use the [Drive probe](../SKILL.md#drive) before claiming a runnable
entry. Inspect the cluster-tile term and public evaluator separately from
Python registration. CPU setters are in python/src/bindings/evaluator_setters.h.
See the [printed reference](../../../../regressions/forcefield/radial/REFERENCE.md)
for components, units and provenance.
