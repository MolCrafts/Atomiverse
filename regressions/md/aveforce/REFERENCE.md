# Group mean forces during Verlet integration

Reproduce [the printed checkpoints](lammps.jsonl) with one rank of LAMMPS
22 Jul 2025 from the repository root.

```sh
python tools/lammps_oracle/pin_aveforce.py > regressions/md/aveforce/lammps.jsonl
```

The [four-atom LJ deck](../../../tools/lammps_oracle/inputs/force_projection/in.force_projection)
uses unshifted LJ with ε = σ = 1, cutoff 2.5, skin 0.3 and timestep 0.002.
The pin script fills the projection slot and records run 0 then run 1 with
pre no. Each pair starts fresh. The cases are no fix, type 1 with mixed
axes, type 1 with all axes disabled, singleton type 2, absent type 4 and
all atoms. The last case includes gravity of magnitude 0.25 along (1,2,2)
with its energy enabled so each original total is away from cancellation.

[FixAveForce::post_force and compute_vector](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_aveforce.cpp)
give the reference. Sum the original forces over the selected rows, then
assign each enabled axis its sum divided by the count plus the offset.
Two linear passes require constant storage per thread. On the mixed type 1
case at step zero LAMMPS prints original totals (1.9495211698429868,
2.5308163317935994, −0.9591457098931757). Atoms 1 and 4 both receive
x = 0.9747605849214934 and z = −0.6045728549465879.

For each pair, initialize a molpy Frame from the step-zero tags, types,
type masses, positions and velocities in a cube of side 12. Attach
`LJCut(1, 1, 2.5, energy_shift=False)`, the indicated gravity when present
and `FixAveForce(*offsets, type_id=type_id)` when offsets are supplied.
Compare public MD.run for one step directly and after zero steps. Compare
ID-ordered interleaved xyz positions, velocities and forces, potential
energy, last_original_force and configurational virial (pressure times
volume in xx, yy, zz, xy, xz, yz order) at 1e-8 relative with exact zeros.
Check untouched components against the initial control exactly. Adding
the mixed offsets to the two individual control forces instead must fail.
