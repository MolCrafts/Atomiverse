# Fixed Morse wall

LAMMPS stable_22Jul2025, single rank, metal units. Reproduce from the repository root
with the LAMMPS Python module for the first command and Atomiverse for the second.

```sh
python tools/lammps_oracle/pin_wall_morse.py > regressions/forcefield/wall-morse/lammps-20250722.jsonl
python regressions/forcefield/wall-morse/replay_python.py
```

The generator fills `tools/lammps_oracle/inputs/wall-lj/in.wall` with each
record's coordinates and wall coefficients. For distance d in (0, cutoff),
LAMMPS `src/fix_wall_morse.cpp` (`precompute`, `wall_particle`) uses
q = exp(−α(d − r₀)), U = ε(q² − 2q) minus its cutoff value and
F = 2εα(q² − q). Each face contributes side × F to its own reaction,
the opposite force to the atom and dF to the normal virial. The CPU
checks every owned distance before writing, then evaluates one exponential
per active distance. Both passes are linear in the owned atom count.

The 44 cases cover six orientations, slabs, cutoff exclusion, equilibrium,
a corner, four invalid contacts and one 0.001 ps Verlet step. Compare energy,
tag-ordered forces, reactions, six virials, position and velocity at relative
tolerance 1e-8 with exact zeros. The shared replay converts pressure in bar
with the LAMMPS metal constant and adjusts the MD mass by the ratio of
force-to-acceleration constants. Contact must raise the LAMMPS diagnostic.

For timing, run `OMP_NUM_THREADS=1 python benchmarks/compare/wall-morse/compare.py`
with both packages available. Five alternating pairs of 100-step runs use
46,656 atoms at reduced density 0.8 and two faces. The slab is periodic in
x and y with reflecting guards at the z boundaries in both programs.
The primary case uses shifted LJ interactions with cutoff 2.5 and skin 0.3.
The companion case omits pair forces to isolate the wall and MD costs.

To run the primary slab once with either engine, use its Python environment.
Each command warms up with zero steps and prints the elapsed seconds and
final potential energy in reduced units as JSON. Use the alternating comparison
above for speed comparisons and the energy check.

```bash
OMP_NUM_THREADS=1 python benchmarks/compare/wall-morse/bulk.py --engine cpu
OMP_NUM_THREADS=1 python benchmarks/compare/wall-morse/bulk.py --engine lammps
```
