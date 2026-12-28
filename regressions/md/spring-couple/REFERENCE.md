# Two-group harmonic spring

LAMMPS 22 Jul 2025 (20250722), LJ units, one rank. From the repository root
run `python tools/lammps_oracle/pin_spring_couple.py` with the LAMMPS Python
library to regenerate [the observations](lammps.jsonl) from the
[input template](../../../tools/lammps_oracle/inputs/spring-couple/in.spring-couple).
Run `python benchmarks/compare/spring-couple/replay.py` with Atomiverse.
The gate is 1e-8 relative per scalar and component, exact for zero.

The two groups share atom 2. Atom 3 has a y image that shifts x by 2
even though y is disabled. Atom 4 is a spectator. The records contain
step zero and two continued single steps for both extension and compression.
Compare total potential energy, fix energy, the three fix force components,
signed magnitude and all atom forces in ID order after permuting input rows.

Following LAMMPS src/fix_spring.cpp (FixSpring::spring_couple) and
src/group.cpp (Group::xcm), one linear pass sums masses and first moments
of unwrapped positions for both masks. Subtract the offset from B minus A
and zero disabled axes to get d. With r = max(|d|, 1e-10), energy is
K(r − r0)²/2 and the force on A is K(r − r0)d/r. A second linear pass
applies each group's signed force weighted by the atom's fraction of group
mass. Both terms apply to shared atoms. No virial is added.

For bulk comparison use `benchmarks/compare/spring-couple/bulk.py prepare liquid.npy`
with LAMMPS, then use modes `cpu` and `lammps` with the same file.
Both restart from wrapped positions with zero images and identical velocities.
