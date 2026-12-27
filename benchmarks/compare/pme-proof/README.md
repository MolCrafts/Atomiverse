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
exceeds 0.5. Both drivers use unit masses, zero initial
velocity, α = 0.48, cutoff 12, skin 0.5 and velocity Verlet with
step 0.0001. The neighbor radius is below half the full cell edge.

For the initial state the independent LAMMPS Ewald reference uses
the motif with periodic images out to radius 14. Translation symmetry
repeats its forces and multiplies energy and virial by 27.
Only reciprocal vectors of the motif have
nonzero structure factor in the repeated cell. At cutoff 14, reciprocal bounds
12 and 16 must agree to 1e-12 relative. At bound 16, reducing the
cutoff from 14 to 12 must change each component by at most 1e-8
relative. Both timed solvers process the full cell. Check every
energy, force and virial component at the timed mesh
and at 25% more grid points per axis against the cutoff 14,
bound 16 reference to 1e-8 relative before timing.

- CPU SPME uses order 12 and 144³ points.
- The matched comparator uses LAMMPS ik PPPM at order 7 and 360³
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

The default timing runs CPU SPME followed by matched PPPM from identical
coordinates in each round. Round 0 is a five-step warm-up excluded from
the minima. Rounds 1 through 5 each run 100 steps per method with energy
and virial requested every step.
Compare the best MD profile loop time with the best LAMMPS loop time
in seconds. The separate wall times include setup and extraction.
The driver records component timings explicitly so the loop duration and
completed step count are available even when profiling defaults to off.
Component profiling disables CUDA graph capture.

Both commands below retain all initial accuracy checks, including native
PPPM. The first reports the paired minima `t_s` and `t_oracle_s`. The
second times native PPPM separately and reports `native_s`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/compare/pme-proof/run.py --jobs 3
python benchmarks/compare/pme-proof/run.py --jobs 3 --native-only
```

By default rounds run serially. On a host with enough memory for three
independent meshes and neighbor lists, `--jobs 3` runs the five rounds
with up to three in flight after warm-up. Each worker runs one method at a time on
one thread and one rank. Match records by `rep` because output from
different rounds can interleave. Use the same concurrency for comparisons.

## Check the CUDA helper

The timing commands above use CPU SPME. When calling the helper with
`device="cuda"`, it requests pressure every step and discards the series.
This makes all six virial components available in the returned array,
including at step zero. Thermo output alone leaves those components zero.

With a CUDA build, check both meshes before timing the helper. Run from
the repository root with the same single-thread settings as above.

```sh
PYTHONPATH="benchmarks/compare/pme-proof:$PYTHONPATH" python - <<'PY'
import run

with run.lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    ref = run.reference(sim, "ewald", 16, 0, run.REF_RC)
    assert run.compare("ewald", 12, run.reference(sim, "ewald", 12, 0, run.REF_RC), ref) <= 1e-12
for mesh in (144, 180):
    _, cpu = run.cpu(mesh, 0)
    _, cuda = run.cpu(mesh, 0, device="cuda")
    assert run.compare("cuda vs Ewald", mesh, cuda, ref) <= 1e-8
    assert run.compare("cuda vs CPU", mesh, cuda, cpu) <= 1e-9
PY
```
