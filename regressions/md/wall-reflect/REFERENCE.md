# Fixed specular faces

LAMMPS 22 July 2025 (20250722, Python distribution 2025.7.22.4.0)
produced `pins.jsonl` on one rank. From the repository root, with that
LAMMPS package available, regenerate with

```sh
python tools/lammps_oracle/pin_wall_reflect.py > regressions/md/wall-reflect/pins.jsonl
```

The script fills `tools/lammps_oracle/inputs/wall-reflect/in.wall` with
six deterministic initial states, numeric planes in box units and boundary
flags. The LJ timestep is 0.25, masses are one and there are no interactions.
The enclosing fixed domain extends to ±32. Each state records LAMMPS
`gather_atoms` doubles by ID in x, y, z, vx, vy, vz order.
The periodic controls record the rejected dimension.

In stable_22Jul2025, `src/verlet.cpp` (`Verlet::run`) calls post-integrate
after drift. In `src/fix_wall_reflect.cpp`, `FixWallReflect::post_integrate`
visits faces in order. For a low plane at c, `wall_particle` replaces x
by c + (c − x) if x < c. For a high plane it uses c − (x − c) if x > c.
A hit negates the normal velocity. The CPU scan uses the corresponding
two contiguous columns, O(owned atoms) work per face and constant extra
space per worker. No force, impulse integration or collision-time solve
is needed.

Run `python regressions/md/wall-reflect/replay.py` with Atomiverse installed.
The public driver uses a zero electric field on neutral atoms for free
flight. Compare shuffled rows by tag at setup and after each run. Zero
and unchanged components must match exactly. Other components must satisfy
`abs(actual - reference) <= 1e-8 * abs(reference)`. Individual faces cover
both senses on every axis. The six-face run includes simultaneous double
and triple impacts, stationary and tangential motion, exact contact followed
by a crossing and repeated rebounds. The split trajectory at steps 0, 1,
2, 9 and 17 must end exactly at the uninterrupted result. Omitting xlo
must fail exactly tag 1's x and vx checks at step 1. Each periodic axis
is rejected in LAMMPS and MD rejects a face on a periodic Frame axis.

With both packages installed, run
`OMP_NUM_THREADS=1 python benchmarks/compare/wall-reflect/compare.py`.
The slab contains 36³ tagged particles at LJ density 0.8. Both programs
use unit masses, shifted lj/cut with unit parameters, cutoff 2.5, skin
0.3, timestep 0.004 and NVE integration. The x and y axes are periodic.
Numeric faces at zero and the box length reflect particles along z.
Only periodic directions generate halo images. Five pairs of runs each
start from the same seeded state and warm up with a zero-step evaluation.
After 100 steps compare positions (modulo lateral translations), velocities,
forces and potential energy by the same relative bound of 1e-8. Check
particle count, confinement and changes of normal velocity sign.
