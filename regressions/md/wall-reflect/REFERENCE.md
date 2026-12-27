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
is rejected in LAMMPS and a defined Frame cell rejects each corresponding face.

With both packages installed, run
`OMP_NUM_THREADS=1 python benchmarks/compare/wall-reflect/compare.py`.
The force-free gas has 37³ tagged particles at unit number density.
After 32 warmup steps, five alternating intervals of 512 steps check
all six components exactly and require velocity reversals on every axis.
