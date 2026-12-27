# Linear drag in velocity Verlet

The single-rank LAMMPS 20250722 Python library printed the records in
`lammps.jsonl` from `tools/lammps_oracle/inputs/viscous/in.viscous`.
From the repository root, use the LAMMPS environment for the first command
and the Atomiverse environment for the remaining commands.

```sh
python tools/lammps_oracle/pin_viscous.py > regressions/md/viscous/lammps.jsonl
python benchmarks/compare/viscous/replay.py
python benchmarks/compare/viscous/replay.py --wrong-scale
```

The last command must fail on the type 2 force at step zero. The deck sets
its scale twice. The second value (1.5) replaces the first (2), as in
`FixViscous::FixViscous` in LAMMPS stable_22Jul2025 `src/fix_viscous.cpp`.
Type 1 uses the base coefficient and type 3 has zero drag.

In LJ units the force is
\(F_i=F_i^{\rm pair}-\gamma s_{t_i}v_i\).
`FixViscous::setup` seeds the first kick using the input velocity.
Following `Verlet::run` in `src/verlet.cpp` and
`FixNVE::initial_integrate` and `final_integrate` in `src/fix_nve.cpp`,
each kick adds \(\Delta t F_i/(2m_i)\) to the velocity.
After the drift, `FixViscous::post_force` uses the half-step velocity.
That force drives the final kick and the next initial kick. Repeating
`run 1 pre no post no` keeps this force between checkpoints.

The replay loads only the initial state of each case. It checks all
tag-ordered positions, velocities and forces, total potential energy and
six virial components (xx, yy, zz, xy, xz, yz) at steps 0 through 4.
The gate is 1e-8 relative per value with exact zeros. The virial is
`compute pressure NULL virial` times volume in LJ units. Drag alone
contributes zero energy and virial. The LJ cases with and without drag
have identical initial energy and virial, then follow distinct trajectories.

The component precomputes coefficients once. It uses a dense table below
type 4096 and sorted exceptions above that range to bound storage for
sparse IDs. The uniform and dense loops take linear time in the owned atom
count. Looking up an exceptional ID costs logarithmic time in the number
of sparse overrides.

For bulk timing, start in a scratch directory with `repo` set to the
absolute repository path. Use the LAMMPS environment to prepare the same
48,668-atom liquid as the gravity benchmark.

```sh
export OMP_NUM_THREADS=1
python "$repo/benchmarks/compare/gravity/bulk.py" prepare
```

Alternate the following commands five times using the respective Python
interpreters. Both start from `gravity.npz` with masses 1 and 2, evaluate
the initial forces before timing and advance 40 steps of 0.002 LJ time
units with drag coefficients 0.4 and 0.6.

```sh
"$atomiverse_python" "$repo/benchmarks/compare/viscous/bulk.py" cpu gravity.npz
"$lammps_python" "$repo/benchmarks/compare/viscous/bulk.py" lammps gravity.npz
```
