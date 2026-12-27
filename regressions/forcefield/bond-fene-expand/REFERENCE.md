# Expanded FENE bonds

LAMMPS 22 July 2025 (runtime 20250722, single rank, LJ units) produced
[pins.jsonl](pins.jsonl). From the repository root, run the first command
with the LAMMPS Python package and the second with Atomiverse and molpy.

```bash
python tools/lammps_oracle/pin_bond_fene_expand.py > regressions/forcefield/bond-fene-expand/pins.jsonl
python benchmarks/compare/bond-fene-expand/replay.py
```

The pin script supplies the coordinates and coefficients to
`tools/lammps_oracle/inputs/radial/in.dimer` and `in.fene-expand` in the same
directory. Each record starts atom 1 at (origin, 4, 4) and atom 2 at end.
K = 30, R0 = 1.5 and sigma = 1. Compare each epsilon = 0 record to the
matching epsilon = 1 record to isolate the core. The ordinary case uses
`bond_style fene` as a separate zero-offset reference.

The 13 values are unnormalized potential energy, xyz forces in tag order,
then xx, yy, zz, xy, xz, yz virials from pressure times volume. Both public
drivers must match each nonzero component within 1e-8 relative error.
Zeros from axial symmetry must be exact. The oblique case must fail if
delta is omitted. The clamp and fatal records exercise q = 0 and q = −3
separately from the regular spring. Both drivers must raise on the fatal
records. Coincident atoms and zero shifted separation are singular and
are tested as input errors outside the oracle.

## Law and cost

See LAMMPS stable_22Jul2025 `src/MOLECULE/bond_fene_expand.cpp`,
`BondFENEExpand::compute` and `src/bond.cpp`, `Bond::ev_tally`.
For the minimum-image displacement d from j to i, let r = |d|, s = r − delta
and q = 1 − (s/R0)². Reject q ≤ −3. For −3 < q < 0.1 warn and replace
q by 0.1 in both expressions. This continuation prescribes the force
independently of the constant clamped energy.

The spring contributes −K R0² log(q)/2 and radial force −K s/q.
For s² < 2^(1/3) sigma², add 4 epsilon (b − 1/2)² and
48 epsilon b (b − 1/2)/s with b = (sigma/s)^6. Because ds/dr = 1,
multiply the signed radial force by d/r. Tally d ⊗ F_i with the physical
displacement. One pass over cached resolved bonds takes linear time.

For orthorhombic boxes, equal-type runs with consecutive rows at both
ends use xsimd batches. Each batch updates the first endpoints before
reading the second endpoints so shared atoms retain both contributions.
Irregular tuples, partial batches and exceptional distances use the scalar
law. Lane reductions change summation order. The bulk comparison requires
1e-8 relative agreement for energy and each virial component with no
absolute allowance.

## Bulk comparison

With both packages on the Python path run
`OMP_NUM_THREADS=1 python benchmarks/compare/bond-fene-expand/bulk.py`.
It alternates five fresh 100-step NVE runs after warm-up for each system.
The periodic cell contains 37 × 37 perturbed chains of 37 beads at density
0.85. Both drivers start at rest with timestep 0.001, skin 0.3, and
shifted LJ truncated at its minimum, excluding direct bonds. The second
series omits nonbonded forces. Timers cover the public run calls including
initial force evaluation. Frame construction and LAMMPS data loading
precede the timers. The final energy and six virials are checked in each run.

## Device replay

Run `python benchmarks/compare/bond-fene-expand/replay.py --device cuda`
with a double precision build. Each finite result must also match the host
within 1e-9 relative per component, with exact zeros. MD requests the
virial through the pressure recorder. The extra `two-types` record uses
`tools/lammps_oracle/inputs/radial/in.fene-expand-types`. Its 16 entries
include all nine forces on a periodic trimer. A negative shifted separation
on the first bond reverses its radial force at the shared atom.

One thread per resolved bond reconstructs the endpoints, applies the
minimum image and accumulates opposite fixed-point forces. Block reductions
tally requested energy and virial components. The clamp flag is independent
of fatal faults and is read at retrieval. Work is linear in the bond count.

Use `OMP_NUM_THREADS=1 python benchmarks/compare/bond-fene-expand/bulk.py cuda`
to alternate host and device runs without LAMMPS. The `profile` mode brackets
one warmed device run for Nsight Systems with `--capture-range=cudaProfilerApi
--cuda-graph-trace=node`.
