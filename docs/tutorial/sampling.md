# Sampling and Free Energy

Tutorial twin of the [Sampling roadmap](../roadmap/sampling.md).

Monte Carlo and enhanced sampling share the same Frame currency as MD, but
the loop topology differs: MC proposes a trial and accepts or rejects; bias
methods reshape the effective free-energy surface along collective variables.

## What problem this solves

Rare events and free-energy differences are not reachable by plain NVT MD on
laboratory timescales. Sampling methods either change the ensemble (GCMC,
REMD) or add a history-dependent or windowed bias (umbrella, metadynamics)
and reconstruct the unbiased free energy afterwards (WHAM, TI).

## Roadmap spine

| Topic | Roadmap |
| ----- | ------- |
| NVT / NPT / GCMC | [Sampling §1](../roadmap/sampling.md#1-monte-carlo) |
| Umbrella, metaD, REMD | [Sampling §2](../roadmap/sampling.md#2-enhanced-sampling) |
| TI, WHAM, Widom | [Sampling §3](../roadmap/sampling.md#3-free-energy) |

Related pedagogy: [Statistical ensembles](ch11-ensembles.md) (thermodynamic
contexts for NVT/NPT) and [classical MD](ch10-classical-md.md).

## Practice pointers

- `cpu::mc::MC` runs single-rank equilibrium sampling with `set_nvt`,
  `set_npt` or `set_gcmc` and a mover. `cpu::mc::KMC` inherits
  the run lifecycle and uses `set_event` and `set_solver` for continuous-time sampling.
- Bias: `DistanceCV` / `AngleCV` / `DihedralCV` + `HarmonicBias` or
  `Metadynamics` / `Metadynamics1D`.
- Regression reports: [method catalog](methods/catalog.md) (search `umbrella`,
  `metad`, `wham`, `gcmc`, `remd`).

## Restrain a coordinate with a harmonic window

Build with `ATV_BUILD_PATH=ON`. Select distinct atom **tags** in the order
that defines the coordinate. Each selected tag must occur exactly once
among locally owned atoms. Use a single rank. Reordering rows preserves
the selection.

```python
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([17, 4, 81, 39], dtype=np.int32))
atoms.insert("mass", np.full(4, 12.0))
atoms.insert("atomic_number", np.full(4, 6, dtype=np.uint64))
atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
atoms.insert("x", np.array([2., 2., 3., 3.]))
atoms.insert("y", np.array([3., 2., 2., 2.]))
atoms.insert("z", np.array([2., 2., 2., 3.]))
frame["atoms"] = atoms

cv = av.DihedralCV(17, 4, 81, 39)
window = av.HarmonicBias(cv, k=2.5, center=0.0)
driver = av.Evaluate(device="cpu", units="metal")
driver.set_evaluator(window).run(frame)
print(window.last_cv(), window.last_bias_energy())  # π/2 rad, about 3.084 eV
```

Use `av.DistanceCV(17, 4)` for a distance or `av.AngleCV(17, 4, 81)`
for the angle at tag 4. Each bond uses the minimum image. Zero lengths
and undefined torsion planes raise errors. Exactly collinear bonds give
an angle of 0 or π and zero gradient. A small bend defines a plane and
can produce a finite restoring force even very close to π. A planar
torsion with two defined planes is valid.

The window adds $k(ξ-ξ_0)^2/2$ to the energy. Use a positive `k` in run
energy per squared coordinate unit. In metal units the coordinate and
`center` use Å for distance or radians for angles and torsions. The signed
torsion lies in (−π, π]. Exactly planar trans gives +π even when the
plane is tilted or a bond crosses a periodic boundary. Coplanarity is
judged from the stored coordinates and their lattice translations. A
small displacement out of the plane can change the sign. The difference from the center is direct, so
opposite sides of the cut can be nearly 2π apart.

Each window copies its CV. Register multiple windows with repeated
`set_evaluator` calls to add their energies, forces and virials. For dynamics
use `md.set_evaluator(window)` on an `av.MD` driver with an integrator.
After a run, `last_cv()` and `last_bias_energy()` describe the last
evaluation of that window. The Frame reports the combined results.

## Mixing polymer moves

Pass one `MoveSelector` to `set_mover`. Each `add(mover, weight)` gives a
relative draw weight, and each trial picks exactly one child. A selector can
contain another selector. A rejected trial consumes its draw.

```python
import atomiverse as av

mc = av.MC(seed=23)
mc.set_nvt(300)
mc.set_units("metal")
mc.set_mover(
    av.MoveSelector()
    .add(av.TorsionMove(paths=[(23, 24)], max_angle=0.4), weight=4)
    .add(av.CBMCMove(paths=[(24, 25, 26)], trials=6, bond_sigma=1.4, bias_beta=15), weight=1)
)
# Attach the same classical evaluators and neighbor settings used for this
# system in MD, then call mc.run(frame, n_trials).
```

The integer paths are ordered atom tags following existing bonds. The first
tag of a directed bond stays fixed. The remainder of the frame supplies the
environment for candidate scoring. Angles are in radians. `bond_sigma` uses
the active length unit and `bias_beta` is an inverse energy for candidate
selection. The ensemble temperature controls the final Metropolis test.

| Mover | Selection and applicability |
| ----- | --------------------------- |
| `TorsionMove` | Directed bond. Rotate the fragment on the second tag's side. An alternate path across the cut makes the draw ineligible. |
| `EndMerRotationMove` | Three consecutive tags. Rotate the terminal bead around the first bond. |
| `LibrationMove`, `DimerFlipMove` | Three or four consecutive tags. Rotate the interior about the line through the exterior anchors. The affected bond angles must be flexible. |
| `PivotMove` | Directed bond with an isotropic rotation axis through the first tag. The angles at the pivot must be flexible. |
| `ReptationMove` | Whole linear homopolymer paths. Shift coordinates and draw a new end bond from a Cartesian Gaussian. |
| `CBMCMove` | First tag fixed, remaining branch-free flexible segment grown toward a chain end. |
| `ExtendedCBMCMove` | First and last tags fixed. Regrow the flexible branch-free interior using conditional Gaussian draws. |
| `ConRotMove` | Eight consecutive tags with a branch-free moving interior. Change one driver torsion, solve five dependent torsions, and hold the two tags at each end fixed. |
| `ParallelRotationMove` | Six consecutive tags. Change one driver torsion and solve three dependent torsions. Translate the outgoing tail while preserving its orientation. |
| `GeneralizedReptationMove` | Transfer an end bead between linear homopolymers with identical bead and bond parameters. Use it for a bond-only model that permits chain lengths to fluctuate. |
| `AtomIdentityExchangeMove` | Fixed list of pairs of unbonded atom tags. Swap their spatial sites at fixed composition. |
| `VolumeMove` | Isotropic box rescaling for NPT. Use Cartesian particles with compatible molecular geometry. |

Both CBMC movers grow the segment one bead at a time. Each candidate uses
full-frame energy with a provisional completion of the ungrown tail. The
forward and reverse pools share the same auxiliary completion rule. The
reverse pool contains the old bead. The reference Gaussian densities and
the Rosenbluth selection probabilities enter the proposal ratio once.
Use energy evaluators whose scores are reproducible functions of the trial
state. A draw with no valid reverse candidate is rejected.

ConRot and parallel rotation use local deterministic closure followed by
a reverse solve to verify the same branch. The acceptance correction is
the ratio of inverse closure Jacobians. The move is rejected if closure
is singular, fails in either direction or changes the nearest periodic
image of an affected bond.

Topology-changing moves require a target ensemble over both coordinates and
bond graphs. `GeneralizedReptationMove` samples the Boltzmann weight of the
specified Hamiltonian over allowed labeled bond graphs. It conserves the
number of chains and beads, and retains a minimum of two beads per chain.
Combine it with components whose applicability survives the bond change.

## Estimate an excess chemical potential from snapshots

`Widom.sample(frame)` tries uniform ghost insertions without changing the host.
Use a complete single-species snapshot with float64 coordinates and a fully
periodic, zero-origin orthorhombic box. Declare `lj` units explicitly. All
lengths, energies and temperatures are reduced, with $k_B = 1$.

```python
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0], dtype=np.float64))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(12.0)

w = av.Widom(temperature=298.15, diameter=2.0, n_trials=500_000,
             seed=20260723, potential=av.WidomPotential.hard_sphere)
w.sample(frame)
print(w.n_insertions, w.boltzmann_avg, w.mu_ex)
```

Here `diameter` is the minimum allowed center separation. For a cut-and-shifted
Lennard-Jones interaction, use `av.Widom(temperature=1.0, epsilon=1.0,
sigma=1.0, cutoff=2.5, n_trials=1000, seed=1)` on the same frame.

Each call reads the current snapshot and adds another batch to the running
mean weight. Hard-sphere overlaps and exact Lennard-Jones coincidences count
as attempts with zero weight. The estimator
reports $\mu_\mathrm{ex}=-T\log(A)$ in reduced energy
units, where $A$ is the mean insertion weight. At low temperatures,
`w.boltzmann_avg` can round to zero or infinity. The estimator scales the
weights by the largest weight before summing, so `w.mu_ex` remains finite
for finite insertion energies. It returns NaN until at least one insertion
has finite energy. Call
`w.reset()` to clear both totals and replay the seeded sequence.

## Temperature replica exchange

Use `Remd` to sample a cold configuration while allowing exchanges with
warmer replicas. Each slot starts from the same geometry and has its own
velocity Verlet integrator, velocity draw and CSVR thermostat. The Python
interface accepts one `BondHarmonic` evaluator. Supply a nonempty bonds block
with zero-based endpoint rows and positive coefficients for each raw
`type_id`. Calling `set_evaluator` again replaces the copied tables.

Supply finite positive masses for all atoms. Each bond must have a finite,
nonzero minimum-image length. Invalid inputs and nonfinite replica energies
abort the call before it writes results to the Frame.

This dimer uses metal units. Both time arguments are in ps, temperatures
are in K and the energy is in eV. The spring energy is
\(2.5(r-4)^2\) for a distance in Å.

```python
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("x", np.array([13.0, 17.0]))
for key in ("y", "z"):
    atoms.insert(key, np.full(2, 15.0))
atoms.insert("mass", np.full(2, 39.948))
atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

run = av.Remd([200, 600, 1800, 5400], dt=0.001, steps_per_exchange=800,
              seed=7, thermostat_tau=0.1, units="metal")
run.set_evaluator(av.BondHarmonic([2.5], [4.0]))
run.run(frame, n_exchanges=4)
assert run.exchange_attempts == 6
print(run.exchange_accepts, frame.meta["energy"])
```

Choose at least two strictly increasing positive temperatures. Starting
with slots (0, 1), (2, 3), …, alternate with (1, 2), (3, 4), … after each
MD interval. A two-slot ladder has no pair on the second round.

Each call starts fresh from the supplied Frame and restarts the seed.
The counters describe the last completed call. The Frame receives the
coldest slot's coordinates in input order and its serializable metadata,
including potential energy and the configurational virial (`stress`).
The kinetic energy and kinetic tensor describe the replica after CSVR and
exchange rescaling. Accumulated thermostat work stays with its temperature
slot, so `conserved` is the sum of the final potential, kinetic and bath
energies and may jump at an exchange. The Frame's velocities, forces and box retain their
input values. Recompute forces before using them at the returned geometry.
