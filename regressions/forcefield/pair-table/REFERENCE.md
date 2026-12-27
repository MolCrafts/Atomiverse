# Linear pair tables

External reference: single-rank LAMMPS 22 Jul 2025 Update 4
(`lammps-2025.7.22.4.0`, version 20250722), LJ units. From the repository
root with that Python package and Atomiverse available, run

```sh
export OMP_NUM_THREADS=1
python tools/lammps_oracle/pin_pair_table.py > regressions/forcefield/pair-table/lammps.jsonl
python benchmarks/compare/pair-table/replay.py
python benchmarks/compare/pair-table/compare.py --atoms 46656 --steps 100 --repeats 5
```

The [pin script](../../../tools/lammps_oracle/pin_pair_table.py) fills the
[radial dimer](../../../tools/lammps_oracle/inputs/radial/in.dimer) and
[typed chain](../../../tools/lammps_oracle/inputs/pair-table/in.chain) decks
from the [table sections](../../../tools/lammps_oracle/inputs/pair-table/tables).
Each line of [lammps.jsonl](lammps.jsonl) records the input, version and
`run 0` output. The `values` array holds total potential energy
(`thermo_modify norm no`), tag-ordered xyz forces and the six physical
virials (xx, yy, zz, xy, xz, yz) from virial-only pressure times volume.
For example, line 1 gives energy 5.5625 and first x force
−3.7597152853892304. Check every nonzero component at 1e-8 relative
error and require exact zeros, including the cutoff and excluded chain.
Both local MD at zero steps and Evaluate use the same pins.

## Interpolation

See [LAMMPS pair_table.cpp](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/pair_table.cpp),
`PairTable::coeff`, `spline_table`, `compute_table` (LINEAR) and `compute`.
For N samples and M internal nodes, form the grid
qₖ = r₀² + kΔ with Δ = (cutoff² − r₀²)/(M − 1).
Exact RSQ matches use the input values. Otherwise solve the clamped cubic
spline system in radius for both columns with one tridiagonal elimination.
Energy slopes are −F at either end. Force slopes are FPRIME or the endpoint
secants. A forward cursor locates successive nodes in O(N + M) total time.

Store E and G = F/r with their forward differences at each interval.
For q = r² in the active range, k = floor((q − q₀)/Δ) and
t = (q − qₖ)/Δ. The cutoff itself is excluded. If rounding maps an
interior distance to the final node, use the last interval (k = M − 2).
The two independent linear interpolants yield energy
w(Eₖ + tΔEₖ) and force w(Gₖ + tΔGₖ)(rᵢ − rⱼ) for shell weight w.
This takes constant work per neighbor. The off-knot case distinguishes
this rule from dividing an interpolated radial force by r.

The comparison runs alternating single-thread NVE trajectories with the
same binary liquid, tabulated LJ coefficients, Verlet timestep 0.002,
cutoff 2.5, skin 0.3 and density 0.8. Each timing covers the public run
including initial forces. Data generation and table setup precede timing.
