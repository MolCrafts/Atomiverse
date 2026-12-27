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

### Try a local closure move

For a linear chain, supply eight consecutive tags to `ConRotMove` or six
to `ParallelRotationMove`. This example uses the default zero-based tags.
The first move holds the two beads at each end fixed. The second translates
the outgoing chain without rotating it.

```python
import atomiverse as av
import molpy
import numpy as np

xyz = np.array([
    [4, 4, 4], [5, 4, 4], [5, 5, 4.125], [6, 5, 4],
    [6, 6, 4], [6, 6, 5], [7, 6, 5], [7, 7, 5],
], dtype=float)
atoms = molpy.Block()
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values.copy())
atoms.insert("mass", np.ones(8))
bonds = molpy.Block()
bonds.insert("atomi", np.arange(7, dtype=np.uint32))
bonds.insert("atomj", np.arange(1, 8, dtype=np.uint32))
bonds.insert("type_id", np.zeros(7, dtype=np.uint32))
frame = molpy.Frame()
frame.box = molpy.Box.cube(30.0)
frame.meta["units_style"] = "lj"
frame["atoms"], frame["bonds"] = atoms, bonds

mc = av.MC(1.0, seed=1, units="lj")
mc.set_evaluator(av.BondHarmonic([0.75], [1.0]))
mc.set_mover(av.ConRotMove(paths=[list(range(8))], max_angle=0.2))
mc.run(frame, 1)
print(mc.attempts(), mc.attempts("displace"), mc.accepts("displace"))
```

To try parallel rotation, replace the mover with
`av.ParallelRotationMove(paths=[list(range(6))], max_angle=0.01)`.
Both movers follow one local root. They do not enumerate every solution.
Even at equal energy, a proposed displacement is accepted with probability
`min(1, D_old / D_new)`, where `D` is the absolute determinant of the
closure derivatives with respect to the dependent torsions. Failed closure
counts as an attempt without a displacement. A rejected displacement restores
the accepted coordinates and energy.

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
