# Periodic PME and PPPM

Run from the root in a Python environment with molpy, FP64 Atomiverse
(KSPACE, MD, NEIGHBOR and POTENTIALS) and LAMMPS 20250722 with KSPACE
and LEPTON. Output includes JSON lines alongside driver messages.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/pme-proof/run.py
```

The 39³ periodic LJ cell contains 46,656 alternating unit charges
at density 0.787. A seeded displacement of each coordinate by up to
0.24 lattice spacings disorders a neutral 12³ motif in a cube of side
13. Repeat it three times per axis. The smallest possible separation
exceeds 0.5. The cutoff of 6 lies inside half the motif edge. Both
drivers use unit masses, zero initial velocity, α = 0.27, a skin of
0.5 and velocity Verlet with step 0.0001.

For the initial state the independent LAMMPS Ewald reference uses
the motif. Translation symmetry repeats its forces and multiplies
energy and virial by 27. Only reciprocal vectors of the motif have
nonzero structure factor in the repeated cell. The two Ewald bounds
12 and 16 must agree to 1e-12 relative. Both timed solvers process
the full cell. Check every energy, force and virial component at the
timed mesh and at 25% more grid points per axis against direct Ewald
to 1e-8 relative before timing.

- CPU SPME uses order 12 and 80³ points.
- The matched comparator uses LAMMPS ik PPPM at order 7 and 180³
  points. Lepton evaluates erfc exactly as in the archived small
  cells. In KSPACE/pppm.cpp, `compute_gf_ik` uses 12.5663706 for 4π.
  Set the LAMMPS dielectric to 12.5663706/(4π) so the reciprocal
  interaction has the same Coulomb constant as SPME. Lepton ignores
  this setting. It also scales the position-independent LAMMPS
  self energy by the inverse dielectric. Leave that small offset in
  the energy comparison. Direct Ewald uses unit dielectric.
- For context, native PPPM uses the same mesh, unit dielectric and
  coul/long with tables off. Its erfc approximation and reciprocal
  coefficient can miss the target. Its errors and runtime are
  diagnostics only.

The program alternates three fresh runs from identical coordinates,
discards one warm-up round and prints five measured rounds. Each
loop computes five steps with energy and virial requested every step.
Compare the best MD profile loop time with the best LAMMPS loop time
in seconds. The separate wall times include setup and extraction.
