# Completed Verlet steps with RATTLE

The external reference is LAMMPS 22 July 2025 (Python wheel
2025.7.22.4.0). Run from the repository root with the matching MPI launcher
and LAMMPS module, then use an environment with Atomiverse and molpy for replay.

```sh
mpiexec -n 2 python tools/lammps_oracle/pin_rattle.py > regressions/dynamics/rattle/reference.jsonl
python regressions/dynamics/rattle/replay.py
python regressions/dynamics/rattle/replay.py --paired
python regressions/dynamics/rattle/replay.py --shake
```

The last command is a negative control. It must fail the tangent check on
completed steps without RATTLE's velocity projection. The control excludes
the separate startup case.

The deck, case table and input coordinates live in
`tools/lammps_oracle/inputs/rattle/`. The case fields give the central x
coordinate, first bond scale, second bond flag and angle flag. LJ units,
masses 2 and 1, shifted LJ with unit epsilon and sigma, cutoff 2.5, skin
0.3, special weights 0/1/1, timestep 0.001 and zero harmonic stiffnesses
isolate the constraint from bonded forces. The third atom interacts with
the rotating cluster. Both arms have length 1. The rigid angle has cosine
−0.28, giving an outer distance of 1.6 by the cosine rule.

Each JSON line records the version, case, run mode, step, cell, IDs, images
and the gathered x and v triples in ID order. For example, line 2 gives
rotor atom 1 at step 1 as (4.000250106648049, 4.000140052560565,
5.000160065684519) with velocity (0.25021337075762456,
0.14010515392513737, 0.16013141059918182). Line 526 gives startup atom 1
at (4.000533333333333, 4.00024, 5.00032) with velocity
(0.27133333333333337, 0.1496, 0.1728). Its initial bond was 1.002 and
its input velocity was (0.25, 0.14, 0.16).

## Why two oracle ranks

In LAMMPS `src/RIGID/fix_shake.cpp`, `FixShake::pre_neighbor` uses the
closest image to list clusters. A bond spanning a periodic face can appear
twice on one rank. In `fix_rattle.cpp`, `FixRattle::vrattle2` maps the
IDs back to owned rows and applies the same correction twice. At periodic
step 1 the one-rank y velocity of atom 2 was 0.10047975023395925,
versus 0.1005698474702358 for the translated interior rotor.
Splitting along x assigns one endpoint to each rank and recovers
0.10056984747029499. The public CPU replay uses one rank. The bulk timing
lattice keeps every constrained cluster inside the box on one rank.

## Observable and gates

LAMMPS prepares the next drift in `FixRattle::final_integrate` through
`FixShake::post_force`. Atomiverse projects immediately after drift, adds
the displacement divided by the timestep to half-step velocities and
projects velocities after the final kick. Compare completed states because
the two methods store the constraint impulse at different stages.
An initial single-rank CPU or single-GPU `run(frame, 0)` corrects coordinates without
a timestep impulse and projects velocities before force evaluation. A
positive first step count preserves the input for the first kick and drift.

For each constrained edge require |r · r − d²| / d² ≤ 1e−12 and
|r · Δv| / d² ≤ 1e−12 in inverse LJ time. Compare positions modulo the
cell and velocities componentwise to 1e−8 relative, requiring exact zeros.
Check steps 0 through 100, an independent 100-step run and a fresh
17 + 23 + 60 continuation, including agreement of both endpoints.
The separate startup pin checks step zero only.
In FP64, `--paired` runs identical chunks on CUDA and CPU. It requests
the device virial through the pressure recorder and checks potential energy,
tag-ordered force components and six configurational virial entries to
1e−9 relative with exact zeros. At startup the xx virial must also differ
from the physical force moment, confirming a nonzero constraint reaction.
Use `--device cuda` for the LAMMPS state comparison alone.

For the bulk comparison install both Python packages in one environment and
run `OMP_NUM_THREADS=1 python benchmarks/compare/rattle-lammps/run.py`.
It checks all atoms after three warmup steps before timing 100 more steps
per engine in five alternating pairs. Set `OMP_NUM_THREADS=8` for the
threaded comparison. This selects LAMMPS's OpenMP package and suffix,
including `lj/cut/omp`. LAMMPS uses its standard RATTLE fix because the
package has no `rattle/omp` style.

To reproduce the mixed benchmark, run
`OMP_NUM_THREADS=16 python benchmarks/compare/rattle-lammps/run.py --mixed`.
Append `--cuda` to either benchmark command to time CUDA alone without
pressure recording or a LAMMPS installation.
Both lattices contain 46,656 atoms at density 0.8 with 31,104 constrained
bonds. The mixed lattice shifts the row origin to 0.3 lattice spacings
and raises each central atom by 0.45 LJ length units. Every other trimer
also has a constrained angle (7,776 angles). With lattice spacing h,
Atomiverse constrains the end-to-end distance to 2h and LAMMPS uses
the equivalent angle 2 arctan(h/0.45).

### Pair work during the bulk replay

LAMMPS `PairLJCut::compute` checks the cutoff before applying Newton
updates. The uniform CPU SIMD walk masks each batch instead. To reduce
masked work on reused lists, it filters full rows after special exclusions
at radius r_c + b, with b = 0.03 r_c. Track Cartesian displacement from
that snapshot for every explicit row, including shifted ghosts. Refresh
when the largest squared displacement reaches 0.24 b², slightly before
either endpoint could have moved b/2. By the triangle inequality no
omitted pair can reach r_c between refreshes. The physical cutoff test
still applies to every retained pair.

Filtering costs one pass over the outer rows at refresh and one pass
over coordinates per evaluation. A new outer list invalidates the
snapshot. Short rows, fractional weights, type tables and lists exceeding
the reserved storage keep their existing walks.

## Coupled projection

The shared CPU and CUDA solver extends the small simultaneous velocity solves of LAMMPS
`src/RIGID/fix_rattle.cpp` to the position Jacobian as well. For constraint
row i let Bᵢ have entries +1 and −1 at its endpoints, rᵢ be their current
minimum-image separation and sᵢ the direction of the correction. Solve

    Aᵢⱼ = (Bᵢ M⁻¹ Bⱼᵀ) (rᵢ · sⱼ),    A g = b

with diagonal atom masses M. For positions, s is the pre-drift separation
and bᵢ = (dᵢ² − |rᵢ|²)/2. This is a Newton step since atom corrections
are M⁻¹ Bᵀ applied to the vectors gⱼ sⱼ. For velocities, s = r and
bᵢ = −rᵢ · (v₁ − v₂) for the two endpoints of row i, so the same
operation removes the normal velocity directly.

As in `FixRattle::vrattle3`, the two-row solve uses a determinant.
Three-row blocks also use a constant-size determinant expansion. For velocities, triangles and three bonds sharing a center use the same
equations. For positions, branched stars retain sequential corrections.
A correction at the center changes the residual of every other arm.
Matching the order of these impulses matters because even a difference
within the position tolerance can change the next force and NPT virial.
The position matrix can be nonsymmetric. Nearly singular blocks and remaining non-path
sizes use scalar sweeps. Both stages remeasure the residual on the updated
Frame before accepting the result. Each sweep takes linear work in the
number of edges, with at most 500 sweeps.

For connected components with more than 32 constraints, CUDA greedily
colors the bonds (including angle-derived distances) at setup. Each color
has disjoint endpoints, so its corrections commute. A cooperative grid
applies the colors in sequence, giving a Gauss–Seidel sweep in color order
with the same row equations and stopping threshold. Each sweep takes
linear work in the number of constraints and a grid barrier per color.
This applies to initial repairs, reaction stress, drift and velocity kicks.
The molecular cases above retain the fused small-cluster solve.

## Open-chain velocity projection

Run `python regressions/dynamics/rattle/curved_chain.py` from the repository
root. LAMMPS 22 July 2025 limits the clusters discovered by FixShake and
solved by FixRattle. The 600-edge case therefore uses an analytic reference.

For the oriented minimum-image bond vector r, let J have endpoint blocks
+r and −r. Minimizing half the squared mass norm of the velocity change
subject to Jv′ = 0 gives

    (J M⁻¹ Jᵀ) λ = −Jv
    v′ = v + M⁻¹ Jᵀ λ

In path order the diagonal is (1/mᵢ + 1/mⱼ)|r|². Only consecutive
rows share an atom, contributing their dot product times its inverse mass
and the product of the two endpoint signs. The matrix is positive definite
for positive masses and nonzero edges because removing each leaf proves
row independence. LDLᵀ elimination and substitution take linear work and
storage. Each impulse conserves momentum. The solver rechecks the updated
velocities and can reuse the factors within the iteration budget.
The path permutation leaves the position and virial order intact.

Use the LJ settings in `replay.trajectory` with 601 type-2 atoms in a cube
of side 180, consecutive unit bonds, a = 2πi/607, R = 0.4/sin(π/607),
p = i mod 2 and i starting at zero. Add (R cos a, R sin a, 0.6p) to
(90,90,90), increase the first x by 0.005 and set velocities to
(0.02 cos a, 0.01 sin a, 0.03p). With dt 0.001 and 500 iterations the
scalar velocity sweep passed setup but failed after the first final kick.
Skipping satisfied rows moved a residual back one edge per sweep. At
sweep 500 the in-sweep maximum was 1.1456294815354792e-12 and a frozen
scan gave 1.1456304111010155e-12 on zero-based row 97.

| Public call | Max length error | Max absolute r·Δv / target² | Max momentum change |
|---|---:|---:|---:|
| run(frame, 0) | 2.88e-13 | 9.46e-18 | 7.11e-15 |
| run(frame, 4) | 4.52e-13 | 3.88e-18 | 7.11e-15 |

For a separate setup on the unperturbed arc, add M⁻¹Jᵀλ with
λᵢ = 0.01 cos aᵢ to the translation (0.02, −0.01, 0.03). The translation
is tangent and the perturbation mass-orthogonal to every tangent vector,
so the exact projection is the translation. The maximum component error
was 6.94e-18. All three checks require finite states and absolute errors
at most 1e-12.
