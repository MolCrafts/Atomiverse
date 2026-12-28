# Redundant molecular coordinates

## External reference

OpenMM Reference 8.6.1.dev-b399af4, revision
`b399af4725573963b46d6c1083fdcf7a37615857`. Regenerate from the repository root with

```sh
python -B tools/openmm_oracle/pin_internal_coordinates.py tools/openmm_oracle/inputs/internal_coordinates.json > regressions/minimizer/internal-coordinates/openmm.jsonl
```

Each pair of lines in `openmm.jsonl` gives the prescribed state and the
minimum in deck order. Lines 1–8 isolate bond extension, angle bending,
torsion and a crossing of π. Lines 9–12 add AC and a second CD respectively.
Lines 13–16 stretch fixed AB with D mobile, then freeze all four sites.
Lines 17–18 add a disconnected dimer. OpenMM uses massless anchors, a
1e-9 kJ/mol/nm tolerance and a 1000-iteration limit.

The reference kernels in `platforms/reference/src/ReferenceKernels.cpp` call
`SimTKReference/ReferenceBondForce.cpp` (calculateForce) and the harmonic
bond, angle and proper dihedral interactions (calculateBondIxn).
`openmmapi/src/LocalEnergyMinimizer.cpp` and
`SimTKReference/ReferenceMinimize.cpp` minimize in Cartesian coordinates
with L-BFGS. The reference retains physical anchor forces.

For energy in eV and length in Å the native factors are 96.48533212331002
kJ/mol per eV and 0.1 nm per Å. OpenMM's harmonic coefficient is twice
the coefficient of the square, with another factor of 100 for lengths.
The torsion is 1 + cos(φ − 0.25) eV. From unwrapped positions and **all**
forces the extensive virial is Σ (rᵢ − r₀) ⊗ Fᵢ in xx, yy, zz, xy, xz, yz
order. The strained minimum has 0.5 × 0.25² = 0.03125 eV, opposite y
reactions of magnitude 0.25 eV/Å and Wyy = −0.3125 eV.

## Public replay

Link `cpu.cpp` with atomiverse in FP64. With logging off feed one line per
initial record on stdin containing the case name, atom count, number of
anchors from the deck and flattened xyz_A. The client prints the stage,
energy, six virial entries, positions and Cartesian forces. Compare
`initial` to the odd lines, and both `minimum` and the fresh Evaluate
`replay` to the even lines. Require ForceConverged before budget exhaustion
and bitwise unchanged fixed positions and images. A failed trial must
restore the accepted energy shares, virial, positions, images and forces.

Use 1e-9 relative per nonzero energy, force and virial component. For
analytical zeros (including residuals below 1e-12 in the pins), use
1e-9 absolute in eV or eV/Å. Compare anchored positions to 1e-9 Å. For
each free fragment compare all pair distances to 1e-9 Å and the chain's
signed triple product to 1e-9 Å³ to exclude mirror images.

## Analytical checks and algorithm

At A=(0,1,0), B=(0,0,0), C=(1,0,0), D=(1,cos φ,sin φ) the legs have
unit length and both angles are π/2. The signed torsion is φ. Its minimum
is 0.25 − π modulo 2π, with zero energy and force. The three lengths,
two angles and torsion determine the free chain up to six rigid motions.
Differentiating the cosine law gives
drAC = (drAB + drBC + dθABC)/√2 at this point. Rank remains six.
Fixing ABC leaves three independent motions of D. Duplicating a distance
splits its minimum-norm conjugate force equally between both rows.

Use the Wilson matrix B = ∂q/∂x (Wilson, Decius and Cross, *Molecular
Vibrations*, 1955) and redundant coordinates as in Peng et al.,
J. Comput. Chem. 17, 49–56 (1996), DOI
`10.1002/(SICI)1096-987X(19960115)17:1<49::AID-JCC5>3.0.CO;2-0`.
Use one run length per radian, minimum-image bond vectors and zero fixed
columns. Distance gradients are opposite unit vectors. With unit angle
legs u,v the first derivative is (u cos θ − v)/(r sin θ), the other
swaps the legs, and the vertex balances both. Differentiate the signed
atan2 of oriented plane normals for torsions. Zero legs, collinear angles
and undefined torsions are singular geometries.

The Atomiverse step follows virtual work. For mobile g = −F solve
h = (Bᵀ)⁺g, then d = B⁺h. The internal target is q − αBd, which
projects the scalar inverse-curvature step into range(B). Start at
x − α(d + g − Bᵀh) so incomplete topology retains Cartesian descent.
Limit both primitive increments and individual atom motion. Recompute B
and correct with B⁺(target − q), wrapping torsion differences by
atan2(sin Δ, cos Δ). Stop at residual or correction norm ≤ 1e-12 in
run lengths. Retry with half the step for a singular trial, increasing
residual, failed solve, oversize motion or non-descent. Allow 24
corrections and 24 outer trials. Test the actual Cartesian displacement
by Armijo with coefficient 1e-4. When predicted and observed changes are
within 8 machine epsilons times max(1, |E|), also accept continued descent
at the trial endpoint. Only the Cartesian criterion judges convergence.

For narrow mobile Jacobians the CPU first tries a banded Cholesky solve
of H = BᵀB. For Bx = b solve Hx = Bᵀb. For Bᵀx = b solve Hy = P b
and return By, where P projects onto the mobile row space of B.
Fixed columns contribute nothing. One missing pivot can represent rotation
around the anchor axis. Back substitution from that pivot gives a candidate
unit null vector z. Require ‖Bz‖ ≤ τ and project out z from the Cartesian
right-hand side or solution to obtain the minimum-norm result. Both solves
must pass the same explicit stationarity test as LSQR.

For n Cartesian components and band width w, factorization takes O(nw²)
work after linear assembly and uses O(nw) storage. Reuse the factor until
the next Jacobian update. Limit band storage to nine doubles per mobile
incidence. Wider bands, multiple missing pivots and failed residual checks
use the iterative solver.

Use zero-start LSQR (Paige and Saunders, ACM TOMS 8, 43–71, 1982,
DOI 10.1145/355984.355989). For A = B or Bᵀ the numerical cutoff is
τ = 1e-12 times the largest mobile row norm of B. Require
‖Aᵀ(Ax − b)‖ ≤ τ‖b‖ within 256 iterations. A small pivot without
stationarity fails. The independent small-case SVD is in the unit suite.
Connected fragments have independent solves, with one global energy
test. Each matrix product uses primitive blocks or reverse incidence.
Storage and work per Krylov iteration are linear in atom and primitive
counts, including for duplicate rows.

On CPU each atom owns a contiguous range of (row, leg) entries in
primitive order. Fixed atoms have empty ranges. The transpose product
gathers three components together. Both products write Ax − c y directly
after accumulating each output, so y can hold the previous recurrence
vector. After each rotation, LSQR estimates the normal residual norm as
α |c φ|. When the estimate is at or below tolerance or the iteration is
the last one, LSQR forms r = Ax − b using c = 1 and computes Aᵀr. It
accepts the solution only if the explicit norm ‖Aᵀr‖ is within tolerance.
Earlier iterations with an above-tolerance estimate skip both products.

For m rows and n Cartesian components,
the two solve directions share 2(m + n) + max(m, n) scratch doubles.
Two vectors have the right-hand side length and three have the solution
length.

## Fixed-budget comparison

Build `atv_perf` with benchmarks, minimization, evaluation, neighbors and
potentials enabled. From the repository root with NumPy and OpenMM installed,
run the following command for a build in `build`.

```sh
python benchmarks/compare/internal-coordinates-openmm/compare.py build/bin/atv_perf --side 23 --steps 10 --threads 8
```

The periodic box contains four sites per cell at number density 0.8.
Use the same numerical length and energy scales in both programs, mapping
one run length to 1 nm and one energy unit to 1 kJ/mol in OpenMM. Each
chain excludes all intrachain pairs. The shifted Lennard-Jones cutoff is
2.5 and the native neighbor skin is 0.3. The comparison checks the initial
energy and force norm to 1e-5 relative for the mixed-precision OpenMM CPU
workload. The Reference replay above supplies the componentwise accuracy
checks.

Both minimizers use zero stopping thresholds. OpenMM counts accepted moves
in a warmup to keep Python callbacks out of timing. The native case checks
the move count on every sample. Five alternating pairs time the public
minimization calls from fresh positions. Compare the minimum `t_s` with
the minimum `t_oracle_s`. Setup is reported separately. Wilson steps and
Cartesian L-BFGS steps can reach different energies after a fixed number
of moves.

## Fragment solver checks

The CUDA solver assigns one warp to a fragment when both matrix dimensions
fit. Otherwise a cooperative launch divides resident blocks into teams.
Each team strides over fragments and tiles the Cartesian and primitive
indices across its warps. CUB reduces each warp’s partial norm or slope.
One lane per warp contributes to a team scalar by atomic maximum or sum.
A barrier separates initialization, accumulation and broadcast. The
whole grid synchronizes only when a single team occupies it.
Setup reads ordered local legs after tag resolution and stores the reverse
incidence of each mobile site. A team gathers each component of Bᵀh in
row order. It uses a maximum followed by a sum of scaled squares for each
Krylov norm, and keeps the LSQR and nonlinear correction loops inside the
team. Five vectors of length max(3N,M) suffice for the Krylov workspace
on a fragment of N sites and M rows. Each product takes O(N + M) work.
An isolated site has M = 0 and retains its Cartesian direction.

For a fixed first site and two identical unit distance rows, a mobile
radial gradient of 2 gives h = (1,1) and a radial direction of 1. Across
a periodic boundary at length 10, take x = (9.5,0.5). A step of 0.1
therefore gives (9.5,0.4). For a single unit bond from the origin to
(1,0,0), a tangential gradient (0,1,0) leaves the target length unchanged.
The minimum-norm radial correction takes the trial to
(1,−0.1,0)/√1.01. These checks isolate the transform from the energy test.
Only the global slope and energy enter the backtracking decision. Its
first acceptance fixes the step for all subsequent scheduled trials.

## Device trials and force replay

Link `cuda.cu` against atomiverse in FP64. Feed the same line format as
`cpu.cpp`, once for **each** initial and minimum geometry in `openmm.jsonl`.
The `evaluate` lines report the public Evaluate result at the supplied
coordinates. Compare the energy, all six virial components and all forces
against that record with the componentwise tolerances above. This isolates
the force calculation from the optimizer's choice of coordinates.

For each candidate, a team reduces the actual Cartesian slope and maximum
absolute displacement of one fragment. A device reduction sums the slopes
and LSQR counts, takes the largest displacement and propagates any failure.
A singular fragment vetoes the entire candidate before any position changes.
All trials start with the saved image counters. If no trial is accepted,
restore the original primary and correction words, image counters, encoded
forces (including reactions) and system scalars (including the energy
breakdown and stress). These operations need linear storage and linear work
outside the fragment solves.

For example, pin the first of three sites at x = (0, 1, 2) and apply
x forces of (8, −2, 1) times 2048. The factor 2048 gives integral fixed-point
ticks. With no bonds and a displacement cap of 0.5, the mobile sites move
by (−0.5, 0.25) and the global slope is −2560. With a unit bond between
the first two sites and a cap of 1, the first trial collapses the bond.
The isolated site must stay at 2 until the halved step succeeds.

### Public CUDA minimization

With no arguments the CUDA client evaluates all 18 records as above.
Pass `minimize` with the nine initial records to run the same optimizer
parameters and five convergence thresholds as the CPU replay. Pass `host`
to add a neutral host criterion and repeat the comparison on the synchronous
path. Compare the printed `minimum` and fresh `replay` with the same gates as
the CPU client. Resolve periodic position differences modulo the 20 Å cell.
The diagnostic stream reports completed moves, summed solver iterations,
stop reason, energy, maximum and RMS force, maximum and RMS displacement
and absolute energy change.

The scheduled force phase evaluates the first proposal. A device predicate
enables force replay only for valid descending retries. The terminal verdict
guards the entire move independently of this predicate. Restoration precedes
metric publication. For displacement use the saved position shifted by
−H times the change in image counters, including moves beyond half a cell.


For a fixed cell the optimizer prepares two CUDA graphs at setup. One
tests whether a trial is active before transforming coordinates and
reducing the initial slope. The other tests whether the trial requested
forces before reducing the endpoint slope. An inactive proposal clears
both force flags. The force callback stays on the driver stream between
graphs. A host criterion or enclosing capture uses predicated kernels.
The first accepted state survives all remaining scheduled retries.

## Python replay and connected backbone

From the repository root with OpenMM 8.6.1.dev-b399af4 run

```sh
python tools/openmm_oracle/pin_internal_chain.py tools/openmm_oracle/inputs/internal_chain.json > regressions/minimizer/internal-coordinates/chain.jsonl
python regressions/minimizer/internal-coordinates/replay.py
```

Run the second command in the Atomiverse environment. With an MPI-enabled
launcher also run `mpirun -np 2 atomiverse regressions/minimizer/internal-coordinates/replay.py --launcher`
to check rejection before task dispatch.

The nine original cases use inverse curvature 0.8 and the bounds above.
The Python client forms the molecular virial from positions relative to
atom zero and the full Cartesian forces, including reactions. The native
client separately checks the stress accumulator. Releasing the first
strained anchor must change the final energy by more than 1e-7 eV.

The extra 24-site backbone starts from a distorted planar trans zigzag.
Both terminal atoms are immobile. OpenMM Reference uses zero masses,
no distance constraints and LocalEnergyMinimizer.minimize. Compare the
minimum, since ReferenceMinimize.cpp uses Cartesian L-BFGS. The bond and
angle spring constants in OpenMM include a factor of two and the bond
constant also includes the squared Å/nm conversion. Each torsion has
periodicity one and phase zero. All three primitive curvatures at equilibrium
are unity in the Wilson metric, so the chain uses unit inverse curvature.
Use 1e-7 eV/Å for the force tolerance (converted to kJ/mol/nm for OpenMM).
Atomiverse also checks both displacements at 1e-7 Å and energy change at
1e-12 eV. Require convergence before 1000 steps, energy within 1e-7 eV
and each force within 1e-6 eV/Å, including after fresh evaluation.
