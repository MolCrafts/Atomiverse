# Line and plane forces in velocity Verlet

The input is [in.force_projection](../../../tools/lammps_oracle/inputs/force_projection/in.force_projection).
From the repository root, use the single-rank LAMMPS 22 Jul 2025 Python library
with exceptions enabled to reproduce [lammps.jsonl](lammps.jsonl).

```sh
python tools/lammps_oracle/pin_force_projection.py > regressions/md/force-projection/lammps.jsonl
```

The first pair of records is the unprojected control. The next pairs cover
both fixes for all atoms and type 1 with directions (2, −3, 5), (−4, 6, −10)
and (0, 1, 0). Each pair starts from the same asymmetric four-atom state,
with masses 1, 2 and 4 in LJ units. LAMMPS prints step zero and advances
one NVE step of 0.002 with unshifted lj/cut 2.5 and skin 0.3. The final two
records capture LAMMPS rejecting zero directions. Arrays are in increasing
atom ID order, with xyz interleaved. Potential energy is extensive. The
configurational virial is the virial-only pressure tensor times volume
in xx, yy, zz, xy, xz, yz order.

The reference is LAMMPS stable_22Jul2025
[fix_lineforce.cpp](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_lineforce.cpp)
and [fix_planeforce.cpp](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_planeforce.cpp),
specifically the constructors, setup and post_force. Atomiverse scales
the direction by its largest absolute component before normalization to
avoid overflow and underflow. With unit vector u, each selected row keeps
(u · F)u for the line or F − (u · F)u for the plane. Both need one linear
pass and constant storage per thread. The current type selection matches
the static LAMMPS type group because the deck never changes types.

With Atomiverse and molpy on the Python path, run

```sh
python -u benchmarks/compare/force_projection/replay.py
python -u benchmarks/compare/force_projection/replay.py --swap
```

The first command checks direct one-step startup and a zero-step call
followed by one step. It compares each position, velocity, force, energy
and virial component with its own trajectory at 1e-8 relative tolerance,
requiring exact reference zeros. Only at step zero do both projections
share coordinates. Their sum must recover the control force on selected
rows and each must preserve unselected forces exactly. The second command
deliberately exchanges the two operators and must fail at lineforce/0/f.

For timing, run the gravity liquid preparation once in a scratch directory
with LAMMPS using `python /path/to/benchmarks/compare/gravity/bulk.py prepare`.
From the repository root, alternate the following commands five times per
style with one thread, also substituting planeforce for lineforce. Both
programs select type 1 and use the same 48,668 atoms at density 0.8, cutoff
2.5, skin 0.3 and 40 Verlet steps of 0.002 after a zero-step warmup.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.compare.force_projection.bulk cpu lineforce /path/to/gravity.npz
python -m benchmarks.compare.force_projection.bulk lammps lineforce /path/to/gravity.npz
```
