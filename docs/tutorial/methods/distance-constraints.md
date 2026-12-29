# SHAKE, RATTLE, LINCS and SETTLE distance constraints

`cpu::md::FixShake` / `cuda::md::FixShake` enforce bond and angle 1–3
distances with iterative force-level SHAKE. `FixRattle` also projects
relative velocities onto the constraint tangent space after the final kick.
Each constraint removes one degree of freedom from temperature and thermostat
calculations. Both components publish the constraint virial, including all six
stress components, for pressure and NPT barostats.

```python
from atomiverse.md import FixShake, MD
from atomiverse.md.integrator import NoseHooverNH

sim = MD(device="cuda", units="real")
sim.set_integrator(NoseHooverNH(1000, 100, 1, 1000, 1.0))
constraint = FixShake(1.0, tolerance=1e-6, max_iter=1000)
constraint.constrain_bond(1, 1.0969)  # the bond type value the Frame stores
sim.set_observer(constraint)
# Install the force field and neighbor list, then build and run on your frame.
```

Use `FixRattle` with the same arguments for position and velocity constraints.
C++ uses the same calls, e.g. `cpu::md::FixRattle{dt, tolerance, max_iter}`.
The driver supplies its integrator timestep through `TimestepConsumer`.
To hold an angle, call `constrain_angle(type, distance_13)`; supply the 1–3
length rather than an angle in degrees. The type is the value the Frame's
bond/angle type column holds — the same index the bonded potential tables
use. Atomiverse's LAMMPS data reader stores zero-based types (LAMMPS bond type
2 becomes 1); a molpy Frame passes its `type_id` through unchanged, so a
1-based molpy `type_id` 2 is constrained with `constrain_bond(2, ...)`.

SHAKE predicts the next unconstrained positions from the current coordinates,
half-step velocities and physical forces. A cluster solve supplies the reaction
forces that make the next drift satisfy the prescribed distances. The forces
are added before the final Verlet half-kick; their virial uses the current bond
vectors and `1/(dt²*ftm2v)`. Initialization uses a full-step velocity and the
corresponding `dt²/2` predictor. A separate coordinate projection handles box
dilation. This is a force-level SHAKE algorithm, without RATTLE's final
velocity projection.

RATTLE accumulates position-projection multipliers before force evaluation
clears the force/stress buffers, then tallies them in `post_force` with
`2/(dt²*ftm2v)` for its half-step impulse. At initialization a coupled solve of
`r·a_relative + v_relative² = 0` supplies the reaction virial without changing
physical forces. CPU MPI counts each redundant cross-rank pair once through
endpoint ownership. CUDA performs one solve per disjoint cluster and supports
graph replay. Constraint failures stop the run rather than returning an
unconstrained trajectory. Lengths, times and pressures follow the driver
unit style. Tolerances below the storage/integration precision floor are
rejected.

## Starting and continuing RATTLE

Register all rules that share an atom on one `FixRattle` so they are solved
together. Separate RATTLE observers must constrain disjoint sets of atoms.
A nonfinite position or velocity residual fails the projection, even if
every other constraint is within tolerance.

For an open chain, register each bond type once. Bonds may appear in any
order and either orientation. Choose `max_iter` for both projection stages.
Allow at least two iterations for a correction and a check of every bond
against `tolerance`. Long chains may need more iterations. See the
[SHAKE / RATTLE roadmap entry](../../roadmap/molecular-dynamics.md#3-constraints-and-virtual-sites)
for solver details.

This example starts an unequal-mass dimer with a slightly stretched bond
and a radial velocity. With a complete frame on one CPU rank or one GPU, the first
`run(frame, 0)` repairs the positions before the neighbor list and physical
forces are computed. It removes relative radial velocity while preserving
linear momentum. There is no drift impulse for this initial repair.
Starting directly with a positive step count uses the supplied velocities
for the first kick and drift and projects velocities after the final kick.
For a direct start or distributed input, supply positions and velocities
that already satisfy the constraints.

```python
import molpy
import numpy as np
from atomiverse.md import FixRattle, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
for key, values in {
    "x": [4.0, 5.002],
    "y": [4.0, 4.0],
    "z": [5.0, 5.0],
    "vx": [0.25, 0.38],
    "vy": [0.14, 0.10],
    "vz": [0.16, 0.14],
    "mass": [2.0, 1.0],
}.items():
    atoms.insert(key, np.array(values))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in {"atomi": 0, "atomj": 1, "type_id": 1}.items():
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

sim = MD(device="cpu", units="lj")
sim.set_integrator(VelocityVerlet(0.001))
sim.set_neighbor(NeighborList(2.5, 0.3))
sim.set_evaluator(LJCut(1.0, 1.0, 2.5, s12=0.0))
fix = FixRattle(0.001, tolerance=1e-12, max_iter=500)
fix.constrain_bond(1, 1.0)
sim.set_observer(fix)
for steps in (0, 17, 23, 60):
    sim.run(frame, steps)
    atoms = frame["atoms"]
    r, dv = (np.array([np.diff(atoms[p + d])[0] for d in "xyz"]) for p in ("", "v"))
    r -= 12.0 * np.rint(r / 12.0)
    assert abs(r @ r - 1.0) <= 1e-12
    assert abs(r @ dv) <= 1e-12
```

Reuse the driver and the unedited frame to continue through step 100.
For a target length d, the two residuals are |r · r − d²| / d² and
|r · Δv| / d², using the minimum-image separation r. The velocity
residual has inverse time units. This example assumes double precision.

## LINCS

`cpu::md::FixLincs{dt, tolerance, max_iter, order}` (Python
`FixLincs(dt, tolerance=..., max_iter=500, order=4)`) takes the same rules and
runs RATTLE's two stages, but solves each cluster with the matrix expansion of
Hess, Bekker, Berendsen and Fraaije, *J. Comput. Chem.* **18**, 1463 (1997)
instead of a constraint-by-constraint sweep. With \(B\) the unit reference
bond directions and \(S = \mathrm{diag}\,(1/m_i + 1/m_j)^{-1/2}\),

\[
(S B M^{-1} B^{T} S)^{-1} = (I - A)^{-1} \approx \sum_{n=0}^{\mathrm{order}} A^{n}.
\]

The position stage first projects the new bonds onto the reference directions,
then applies the rotational length correction \(p = \sqrt{2d^{2} - l^{2}}\)
until every \(|r|^{2}/d^{2} - 1\) is within `tolerance`. The velocity stage
refines the same expansion on \(\mathbf{r}\cdot(\mathbf{v}_i -
\mathbf{v}_j) = 0\). `max_iter` caps the correction sweeps of a stage;
exceeding it stops the run. The converged positions, velocities and virial are
those of RATTLE, so the two are interchangeable in a run.

```python
from atomiverse.md import FixLincs, MD

sim = MD(device="cpu", units="real")
constraint = FixLincs(1.0, tolerance=1e-8, order=4)
constraint.constrain_bond(1, 1.0969)
sim.set_observer(constraint)
```

The expansion converges only while the spectral radius of \(A\) is below
one. Strongly coupled bonds or angles can converge slowly
(a rigid water triangle) or not at all, and `FixRattle` or `FixSettle` is the
solver for those. A higher `order` costs more per sweep and needs fewer sweeps.

For single-GPU C++, add the observer to a CUDA MD driver before calling
`build()`. This example constrains bond type 1 and the endpoint distance
of angle type 2. Use the integrator timestep in the same run units.

```cpp
#include "atomiverse/cuda/dynamics/fix_lincs.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include <utility>

void constrain(ATV::cuda::md::MD& sim, double dt) {
    ATV::cuda::md::FixLincs fix{dt};
    fix.constrain_bond(1, 1.0969);
    fix.constrain_angle(2, 1.78);
    sim.set_observer(std::move(fix));
}
```

The timestep-only constructor uses `FixLincs::default_tolerance()`, 500 sweeps
and order 4. Use a positive order. The GPU tolerance has a floor of 64 times the
integration precision’s machine epsilon. A failed projection raises a
constraint error when the driver retrieves the result. A complete
force-free example is in the
[LINCS record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/lincs).

## SETTLE for rigid water

Use `FixSettle(dt, d_oh=0.9572, d_hh=1.5139)` for three-site water.
The timestep and distances use the run units (fs and Å with `units="real"`).
Start each water at the target distances with velocities consistent with
rigid motion. Give the two hydrogens equal masses. Use three distinct atom
tags per water, with no tag shared between waters. Row order can change.

The example translates one water. Only the oxygen type has a Lennard-Jones
site, so the isolated molecule feels no pair force.

```python
import molpy
import numpy as np
from atomiverse.md import FixSettle, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut, LJTypeCoeff

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(24.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([10, 20, 30], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 2], dtype=np.uint64))
atoms.insert("mass", np.array([15.9994, 1.008, 1.008]))
half = 1.5139 / 2
atoms.insert("x", np.array([5, 5 - half, 5 + half]))
atoms.insert("y", np.array([5 + np.sqrt(0.9572**2 - half**2), 5, 5]))
atoms.insert("z", np.full(3, 5.0))
for axis in "xyz":
    atoms.insert("v" + axis, np.full(3, 0.002))
frame["atoms"] = atoms

sim = MD(device="cpu", units="real")
sim.set_integrator(VelocityVerlet(2.0))
sim.set_neighbor(NeighborList(8.5, 2.0))
sim.set_evaluator(LJCut([LJTypeCoeff(1, 1, 0.1521, 3.1507)], 8.5))
water = FixSettle(2.0)
water.add_water(10, 20, 30)  # oxygen, hydrogen, hydrogen
sim.set_observer(water)
sim.run(frame, 10)
np.testing.assert_allclose(frame["atoms"]["z"], 5.04)
```

Waters can start at rest. If the force on each oxygen acts along its
water's symmetry axis and the hydrogens feel no force, all three sites
accelerate together without rotating. For rotation about the H–H axis,
both hydrogens have the same velocity. Their velocity relative to oxygen
is perpendicular to the water plane. In the H–H rotation test, the
hydrogens retain equal velocities at 1e-11 rad/fs with uniform translation.
Motion below the floating-point resolution of the drift can be lost.

For slow rotation around either O–H bond, SETTLE stores the same velocity
for oxygen and the hydrogen on the axis when their relative motion is
below the projection resolution. The other hydrogen moves relative to
them along the water plane normal. For example, with oxygen at the
origin and the first O–H bond along x, set the second hydrogen's
additional z velocity to its y coordinate times 1e-11 rad/fs.
Use the same registration and timestep as above. An O–H bond is generally
not a principal axis, so this describes the initial motion. SETTLE still
checks the stored velocity along each bond and raises an error if rounding
leaves a relative directional residual of 1e-8 or greater.

Register every water before `set_observer`, which copies the current list.
Python supports local CPU runs without the MPI launcher; C++ also has
`cuda::md::FixSettle` for one GPU. SETTLE supplies the constraints
only. Configure nonbonded exclusions separately if the hydrogen sites interact.
Use `FixRattle` for unequal hydrogen masses or for a constraint virial.

## Scope

These components implement MD distance constraints. CUDA runs on one GPU;
multi-GPU constraint communication and minimization constraints are not
implemented. Statistical comparisons still require matching timestep,
constraints, degrees of freedom, thermostat and barostat parameters.
