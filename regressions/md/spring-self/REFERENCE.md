# Individual harmonic tethers

Single-rank LAMMPS 22 Jul 2025 (20250722, Python distribution 2025.7.22.4.0)
produced [22 observations](lammps.jsonl) in metal units. From the repository
root, run the first command with the LAMMPS Python module and the second
with Atomiverse and molpy installed.

```sh
python -B tools/lammps_oracle/pin_spring_self.py > regressions/md/spring-self/lammps.jsonl
python -B benchmarks/compare/spring-self/replay.py
python -B benchmarks/compare/spring-self/replay.py --cuda
```

The [input deck](../../../tools/lammps_oracle/inputs/spring-self/in.spring-self)
defines the fix before displacement. The script records initial and displaced
states for each Cartesian direction, a tilted cell, an unshifted LJ pair
and a split trajectory. The last case adds two one-step runs with the same
fix. Tags 1 and 3 start with signed images and cross opposite faces.
Tag 2 also moves but is excluded except in the all-atom split case.

## Observable and comparison

[FixSpringSelf::post_force and compute_scalar](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_spring_self.cpp)
use [Domain::unmap](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/domain.cpp).
With cell columns H, image counts n and Cartesian projection P, the displacement
is `d = P (r + H n − r₀ᵘ)`. Since P is symmetric and idempotent, the negative
gradient of `K d·d / 2` is `−K d`. Atomiverse stores origins by tag, resolves
rows after permutations and accumulates the forces and energy in one linear
pass over selected atoms. No spring virial is added.

The replay permutes all input columns at displacement to check that origins
follow tags across continued calls. The CUDA LJ plan keeps row order because
its neighbor list rejects identity edits. The other CUDA cases exercise
permutations without a neighbor list. The replay compares
`spring` (fix scalar), `pe` (including the fix), positions and total forces
in tag order to 1e-8 relative with exact zeros. Images must match exactly.
A short skin triggers image updates on both crossings. The metal-unit mass
is converted so both integrators use the same acceleration per unit force.
LAMMPS uses `ftm2v = 1 / 1.0364269e-4` and Atomiverse derives it from the
elementary charge and Avogadro constant. Multiplying the input mass by
`ftm2v_ATV / ftm2v_LAMMPS` preserves `ftm2v / mass`. Recreating the spring
after the first step gives zero instead of the pinned 48.07873130665847 eV.

CUDA captures origins and initial membership in parallel and radix-sorts
tags once. Identity edits refresh the mapping by binary search. Ordinary
steps use one thread per row with a cached origin index and a block sum
for the energy, so work is linear in the atom count. The private sum is
updated even on steps without a Frame energy request. The `--cuda` replay
also checks against CPU at 1e-9 relative with exact zeros.

## Paired timing

Use one thread in each program. The preparation command equilibrates 50,653
LJ particles at reduced density 0.8 for 500 steps and saves the shared
positions and velocities. Each timed call starts there with unit masses,
unshifted LJ, cutoff 2.5, skin 0.3, default spatial sorting, K = 2.5 and
100 Verlet steps of 0.002. The timed region includes run setup.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
client=benchmarks/compare/spring-self/bulk.py
liquid="${TMPDIR:-/tmp}/liquid.npy"
"$LAMMPS_PYTHON" "$client" prepare "$liquid"
for run in 1 2 3 4 5
do
    python "$client" cpu "$liquid"
    "$LAMMPS_PYTHON" "$client" lammps "$liquid"
done
```
