# Sampling and Free Energy

Status tables: [Sampling roadmap](../roadmap/sampling.md).

Monte Carlo and enhanced sampling use the same Frame as MD, but
the loop differs: MC proposes a trial and accepts or rejects; bias
methods reshape the effective free-energy surface along collective variables.

## What problem this solves

Rare events and free-energy differences are not reachable by plain NVT MD on
laboratory timescales. Sampling methods either change the ensemble (GCMC,
REMD) or add a history-dependent or windowed bias (umbrella, metadynamics)
and reconstruct the unbiased free energy afterwards (WHAM, TI).

## Status by topic

| Topic | Roadmap |
| ----- | ------- |
| NVT / NPT / GCMC / semigrand | [Sampling §1](../roadmap/sampling.md#1-monte-carlo) |
| Umbrella, metaD, REMD | [Sampling §2](../roadmap/sampling.md#2-enhanced-sampling) |
| TI, WHAM, Widom | [Sampling §3](../roadmap/sampling.md#3-free-energy) |

Related chapters: [Statistical ensembles](ch11-ensembles.md) (thermodynamic
contexts for NVT/NPT) and [classical MD](ch10-classical-md.md).

## Practice pointers

- `cpu::mc::MC` runs single-rank equilibrium sampling with `set_nvt`,
  `set_npt`, `set_gcmc`, `set_semigrand` or a custom `set_outcome` policy and a mover. `cpu::mc::KMC` inherits
  the run lifecycle and uses `set_event` and `set_selector` for continuous-time sampling.
- Bias: `DistanceCV` / `AngleCV` / `DihedralCV` + `HarmonicBias` or
  `Metadynamics` / `Metadynamics1D`.
- Recorded comparisons: the
  [`mc`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc) and
  [`sampling`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/sampling) records.

## Transfer particles between two boxes

The [Gibbs particle transfer move](https://doi.org/10.1080/00268978700101491)
keeps both volumes, the temperature and the total particle count fixed.
Each attempt chooses a direction with equal probability. An empty donor
counts as a rejection. Otherwise one uniformly chosen atom moves to a
uniform fractional position in the receiving cell. Its tag, mass, type,
species, charge and velocity travel with it when present. If the boxes
track periodic images, the transferred atom’s counters restart at zero.

The forward proposal density is \(1/(2 N_a V_b)\) and the reverse is
\(1/[2 (N_b + 1) V_a]\), using the populations before the move. The same
particle appears on both sides, so its thermal wavelength cancels.
Both boxes accept together with probability

\[
\min\left(1,\frac{N_a V_b}{(N_b+1)V_a}
  \exp\left[-\frac{(U'_a-U_a)+(U'_b-U_b)}{k_B T}\right]\right).
\]

The boxes have no interactions across their boundaries. Each attempt with
a nonempty donor costs two full evaluations. Accepted energies are reused
within the batch. A single decision protects both sets of coordinates,
forces and virials from rejected trials.

Set the well depth to zero to sample an ideal gas. With six atoms and
volumes 512 and 1024 the population of the first box is binomial with
probability \(1/3\), mean 2 and variance \(4/3\). Sample at fixed attempt
intervals, including rejections.

```python
import atomiverse as atv
import molpy
import numpy as np

boxes = []
for side, tags in [(8.0, [1, 2, 3]), (1024.0 ** (1 / 3), [4, 5, 6])]:
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("mass", np.ones(3))
    for axis in "xyz":
        atoms.insert(axis, np.array([1.0, 3.0, 5.0]))
    f["atoms"] = atoms
    boxes.append(f)

chain = atv.montecarlo.Gibbs(temperature=1.0, seed=19, units="lj")
for i in (0, 1):
    chain.set_neighbor(i, atv.neighbor.NeighborList(2.5, 0.3))
    chain.set_evaluator(i, atv.potentials.pair.LJCut(0.0, 1.0, 2.5))

a, b = chain.run(*boxes, 100)
a, b = chain.run(a, b, 100)
assert len(a["atoms"]["tag"]) + len(b["atoms"]["tag"]) == 6
print(chain.accepts, chain.attempts, chain.last)
```

### Exchange volume at fixed total volume

To let the cells change size, draw \(\delta\) uniformly from
\([-dV_{\max},dV_{\max}]\) and propose \(V'_a=V_a+\delta\),
\(V'_b=V_b-\delta\). A nonpositive or nonfinite volume counts as a
rejection without a redraw. In each box multiply the full cell matrix
and every position by \((V'_i/V_i)^{1/3}\). Fractional coordinates stay
fixed, including in tilted cells.

Writing a position as \(r=H s\) gives \(d^3 r=V\,d^3 s\). Each of the
\(N_i\) atoms contributes that factor. Eliminating the second volume at
fixed total volume leaves a density in \(dV_a\). The forward and reverse
proposal densities cancel, giving the log acceptance ratio

\[
L=N_a\ln(V'_a/V_a)+N_b\ln(V'_b/V_b)
  -\frac{(U'_a-U_a)+(U'_b-U_b)}{k_B T}.
\]

Both boxes are accepted with probability \(\min(1,\exp L)\). There is no
pressure work. A draw uniform in the log volume ratio would introduce
an extra factor of volume for each box. Here the ideal-gas fraction
\(V_a/(V_a+V_b)\) at fixed counts follows
\(\mathrm{Beta}(N_a+1,N_b+1)\).

Reuse the two input Frames in `boxes` above. The first chain fixes both
populations. The second chooses volume exchange or particle transfer
with equal probability at every attempt, using the latest counts and
volumes.

```python
for probability in (1.0, 0.5):
    chain = atv.montecarlo.Gibbs(1.0, 19, units="lj", dv_max=400.0, volume_probability=probability)
    for i in (0, 1):
        chain.set_neighbor(i, atv.neighbor.NeighborList(1.0, 0.1))
        chain.set_evaluator(i, atv.potentials.pair.LJCut(0.0, 1.0, 1.0))
    a, b = chain.run(*boxes, 100)
    assert np.isclose(a.box.volume() + b.box.volume(), 1536.0)
    print(probability, a.box.volume(), len(a["atoms"]["tag"]), chain.last)
```

For the input schema, continuation and limits see
[Gibbs transfers](../user-guide/python.md#gibbs-transfers).

## Estimate the radial mean force

For two unconstrained atoms in three dimensions a complete spherical shell
has measure $4\pi r^2\,dr$. In a periodic box this estimate requires the
entire sampling window to lie within the inscribed sphere of the minimum-image
cell. For a cube of side $L$, keep `upper` at or below $L/2$ throughout
the run, including when the box changes. Beyond this limit ABF still adds
$2k_BT/r$ without correcting for clipped shells.

Along the minimum-image direction $e=(x_i-x_j)/r$,
moving the atoms by $\pm e\,dr/2$ keeps their midpoint fixed.
ABF samples $(F_i-F_j)\cdot e/2 + 2k_BT/r$ using the current distance
and fresh conservative forces. Each bin averages these samples to estimate
$-A'(r)$. For a free pair at $r=3$ and reduced temperature 1.5 the
mean is 1. At this fixed distance the full correction is $-2k_BT/r=-1$.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(24.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
for key in "xyz":
    atoms.insert(key, np.array([9.0 if key == "x" else 6.0, 6.0]))
    atoms.insert("v" + key, np.zeros(2))
frame["atoms"] = atoms
bias = atv.bias.ABF(atv.bias.DistanceCV(1, 2), 2, 5, 3, temperature=1.5, full_samples=4)
md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
md.set_evaluator(bias)
md.run(frame, 4)
assert bias.counts() == [0, 4, 0]
print(bias.mean_forces(), bias.last_cv(), bias.last_bias_force())  # [0, 1, 0], 3, -1
```

Use one ABF instance per top-level, single-rank Verlet trajectory with
`ATV_BUILD_MD` and `ATV_BUILD_PATH` enabled. Give two unique local tags
and a positive temperature in run units (kelvin for metal). Use conservative
forces before feedback. Constraints on the selected atoms, virtual sites,
other adaptive biases and multiple-time-step integration are unsupported.

The window has uniform bins in run length units. The lower bound belongs
to the window, the upper bound lies outside, and internal edges belong to
the bin on the right. At positive distances outside the window, the bias
and sampling both stop. Zero separation is undefined and raises an error.
Empty bins report zero mean force and zero count. All constructor arguments
are read-only properties. For example, the bin width is
`(bias.upper - bias.lower) / bias.bins`, and `bias.cv` returns a copy.

For a bin with $n$ samples including the current one and
$S=$ `full_samples`, the feedback weight is
$w=\min(1,\max(0,2n/S-1))$. The first half of the ramp collects data
without feedback. For mean force $m$, the signed correction $b=-wm$
adds $b e$ to the first atom and $-b e$ to the second. For a free pair at
full feedback, $b=-2k_BT\langle 1/r\rangle_{\mathrm{bin}}$, where the
average includes every distance sampled in the current bin.
The correction adds $r b e\otimes e$ to the requested configurational
virial. Frame energy remains the physical potential energy.

Only production force evaluations add samples. Setup, including
`md.run(frame, 0)`, and trial evaluations use frozen history. Keep the
same driver and Frame to continue sampling, even across coordinate edits.
Passing a new Frame resets the histogram. The lists returned by
`counts()` and `mean_forces()` are snapshots.

## Estimate a density with fixed-width OPES

On-the-fly probability enhanced sampling (OPES) estimates the unbiased
density along one coordinate. This example holds a tagged pair still
with a zero timestep, deposits at two distinct distances, then probes
the frozen density. Build with `ATV_BUILD_PATH=ON` and `ATV_BUILD_MD=ON`.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
for axis in "xyz":
    atoms.insert(axis, np.array([7.0 if axis == "x" else 5.0, 5.0]))
    atoms.insert("v" + axis, np.zeros(2))
frame["atoms"] = atoms

bias = atv.bias.OPES1D(atv.bias.DistanceCV(1, 2), sigma=0.5, temperature=1, barrier=4, bias_factor=5, pace=2)
md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
md.set_evaluator(bias)
md.run(frame, bias.pace + 1)
frame["atoms"].insert("x", np.array([7.5, 5.0]))
md.run(frame, bias.pace)
assert bias.centers() == [2, 2.5]
frame["atoms"].insert("x", np.array([7.125, 5.0]))
md.run(frame, 0)
print(bias.n_kernels(), bias.last_cv(), bias.last_bias_energy(), bias.last_bias_gradient())
```

The probe gives two kernels, distance 2.125, energy about 0.08036547 and
slope about 0.15104821. The radial force on the first atom is the negative
of this slope. For dynamics, set a positive timestep and include the
physical interactions as additional evaluators.

Use one bias per live top-level, single-rank Verlet trajectory, without
rRESPA or ABF. The bias owns a copy of the CV. Use distance in run length
units, angle or signed dihedral in radians, or aligned RMSD in Å with
whole tagged positions and an angstrom run style. Keep torsions away
from the branch cut at ±π because kernel differences are unwrapped.

Following [Invernizzi and Parrinello (2020)](https://doi.org/10.1021/acs.jpclett.0c00497)
and [supporting information, Eqs. 9–10](https://doi.org/10.1021/acs.jpclett.0c00497.s001),
let $t=k_BT$, $A=(1-1/\gamma)t$ and $\epsilon=\exp(-B/A)$.
Use positive temperature in run units (kelvin for metal), bias factor
$\gamma>1$, positive barrier $B$ in run energy units and positive fixed
width $\sigma$ in CV units. Each deposit at $c_i$ has weight
$w_i=\exp(V_{\rm old}(c_i)/t)$, starting with one. With
$g_i(s)=\exp[-(s-c_i)^2/(2\sigma^2)]$, define

$$
S(s)=\sum_i w_i g_i(s),\qquad D=\sum_j S(c_j),\qquad W=\sum_i w_i.
$$

For $n$ kernels, `normalization()` gives the mean density
$Z=D/(n W\sigma\sqrt{2\pi})$ in inverse CV units. The bias and its
fixed-history slope are

$$
V=A\log(n S/D+\epsilon),\qquad
\frac{dV}{ds}=-\frac{A n\sum_i w_i g_i(s)(s-c_i)}
                         {\sigma^2(n S+\epsilon D)}.
$$

A deposition call reports both quantities with the new kernel included.
The kernel's own slope is zero at its center, but it changes the denominator.
The far-tail limit $-B$ bounds the bias from below. Its total range can
exceed $B$. The Frame accumulates the energy, forces $-V'(s)\nabla s$
and configurational virial in xx, yy, zz, xy, xz, yz order.

Empty history gives zero weight sum, normalization, energy and slope.
Deposits occur on production calls `1 + pace`, `1 + 2*pace`, and so on.
Setup, trials and `run(frame, 0)` read the history without advancing it.
Continue with the same driver and Frame to retain the clock and kernels.
A new Frame starts fresh. Read `weight_sum()` for $W$ and use `centers()`
and `weights()` for snapshots in deposition order. Storage and work per
evaluation grow linearly with the kernel count, including repeated centers.

## Deposit joint hills on a distance and an angle

A joint hill is high only where **both** coordinates are near their
deposited values. Give `atv.bias.Metadynamics` the coordinates in order
and a width for each. Here the distance width is 0.5 Å and the angle
width is 30 degrees expressed in radians. The zero timestep holds the
atoms still. After the first deposit, change the geometry and use a
zero-step call to measure the tail of that same hill.

```python
import math

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2, 3], dtype=np.int32))
atoms.insert("mass", np.ones(3))
for axis, column in zip("xyz", [[8.0, 8.0, 10.0], [10.0, 8.0, 8.0], [8.0, 8.0, 8.0]], strict=True):
    atoms.insert(axis, np.array(column))
    atoms.insert("v" + axis, np.zeros(3))
frame["atoms"] = atoms
bias = atv.bias.Metadynamics(
    [atv.bias.DistanceCV(1, 2), atv.bias.AngleCV(1, 2, 3)],
    height=0.1,
    sigma=[0.5, math.pi / 6],
    temperature=300,
    bias_factor=10,
    pace=2,
)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
md.set_evaluator(bias)
md.run(frame, 3)
frame["atoms"].insert("y", np.array([10.25, 8.0, 8.0]))
md.run(frame, 0)
assert bias.n_hills() == 1
assert math.isclose(bias.last_bias_energy(), 0.1 * math.exp(-1 / 8))
md.run(frame, 2)
assert bias.n_hills() == 2
print(bias.centers(), bias.heights())
```

For a stored center $c_k$, let $z_{ka}=(s_a-c_{ka})/\sigma_a$.
The bias sums $G_k=h_k\exp(-\sum_a z_{ka}^2/2)$. Following
[Barducci, Bussi and Parrinello (2008), Eq. 3](https://doi.org/10.1103/PhysRevLett.100.020603),
a deposit at $s$ uses
$h=h_0\exp[-V_{\rm old}(s)/((\gamma-1)k_BT)]$ for $\gamma>1$.
Set `bias_factor=1` for constant heights. The new hill adds its full height
and zero force. At fixed history the force on atom $i$ is
$\sum_a (\sum_k G_k z_{ka}/\sigma_a)\nabla_i s_a$.
The evaluator accumulates all moments in one pass, with work and history
storage proportional to the number of hills times the number of CVs.
Contributions on shared atoms add, including the configurational virial
in `frame.meta["stress"]` (xx, yy, zz, xy, xz, yz in energy units).

Use one bias per live top-level, single-rank Verlet driver without rRESPA.
Register it once. With pace two the deposits occur on production calls
3, 5, 7 and so on. Setup and trial calls leave the clock unchanged.
Continue with the same driver and Frame to retain history. A new Frame
starts empty. Use whole coordinates in an angstrom run style when including
`RmsdCV`. For `DihedralCV`, avoid crossing the signed angle boundary because
the Gaussian uses the ordinary difference in radians.

## Deposit hills on a tagged distance

Use `Metadynamics1D` with a top-level `MD` driver on one rank. Only
the top-level driver reserves space for hills before each run. Nested
`MD` and other drivers, including `Minimize`, reject this bias during
setup. For a fixed restraint, use `HarmonicBias`.

Use a positive Gaussian height in run energy units and width
in CV units. At its center a hill contributes its full height and zero
force for any finite positive width, even when the squared width underflows.
In metal units the example uses 0.1 eV and 0.2 Å at 300 K.
A bias factor of 10 reduces successive heights according to the bias already
present at the current distance. Set it to 1 for constant heights.

This zero-timestep example keeps the atoms stationary to show the clock.
With a pace of two, production calls 3, 5 and 7 add hills. Force setup and
trial evaluations only read the history. Continue with the same MD object
and Frame to keep the hills. A new Frame starts a fresh history.
Register the bias once. Each registration advances the same deposition clock.
Distance, angle, dihedral and aligned RMSD biases contribute to the configurational
virial in `frame.meta["stress"]` (xx, yy, zz, xy, xz, yz in energy units).
Build with `ATV_BUILD_PATH=ON` and `ATV_BUILD_MD=ON` and run without the
MPI launcher. The bias owns a copy of the coordinate. For `AngleCV` and
`DihedralCV`, give the width in radians. The default uses direct subtraction.
For a torsion that crosses ±π, pass `periodic=True` to measure the shortest
signed displacement from each hill. The well-tempered height uses the
sum of those hills before deposition. The new hill adds its full height
to the energy and contributes zero force at its center.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
for axis in "xyz":
    atoms.insert(axis, np.array([4.0, 6.0 if axis == "x" else 4.0]))
    atoms.insert("v" + axis, np.zeros(2))
frame["atoms"] = atoms
bias = atv.bias.Metadynamics1D(
    atv.bias.DistanceCV(1, 2), height=0.1, sigma=0.2, temperature=300, bias_factor=10, pace=2
)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
md.set_evaluator(bias)
md.run(frame, 2)
md.run(frame, 5)
assert bias.n_hills() == 3
print(bias.last_cv(), bias.last_bias_energy())
```

The equivalent C++ example borrows the bias for the lifetime of the driver.

```cpp
#include <iostream>
#include <memory>
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/metadynamics_1d.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 4 + 2 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] = frame.span(kAtom_vz)[i] = 0;
    }
    cpu::bias::Metadynamics1D bias(
        std::make_unique<cpu::bias::DistanceCV>(1, 2), 0.1, 0.2, 300, 10, 2);
    cpu::md::MD md;
    md.set_units("metal");
    md.set_integrator(cpu::md::VelocityVerlet{0.0});
    md.set_evaluator_ref(bias);
    md.build();
    md.run(frame, 2);
    md.run(frame, 5);
    std::cout << bias.n_hills() << " hills at " << bias.last_cv()
              << " angstrom, bias " << bias.last_bias_energy() << " eV\n";
}
```

### Continue on a new Frame

Call `history()` between runs to take an independent snapshot. Continuing
the example above, save the Frame separately and restore the bias once
on a fresh instance. After seven calls at pace two, the next deposit is
on call nine, even though the new driver starts at step zero.

```python
saved = bias.history()
restart = frame.copy()
assert saved.production_calls == 7 and saved.phase == 1

continued = atv.bias.Metadynamics1D(
    atv.bias.DistanceCV(*saved.tags), saved.height, saved.sigma, saved.temperature, saved.bias_factor, saved.pace
)
continued.set_history(saved)
driver = atv.md.MD(units=saved.units_style)
driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
driver.set_evaluator(continued)
driver.run(restart, 0)
assert continued.history().production_calls == 7
driver.run(restart, 2)
assert continued.n_hills() == 4
```

The snapshot holds only bias state. Save positions, velocities and box
with the Frame, and restore any other integrator or sampling state
separately. If the initial coordinate is undefined (for example, two
tagged atoms coincide), correct the positions on the same Frame and
retry `driver.run(restart, 0)`. The import stays pending until the bias
first evaluates its coordinate successfully. After that, changing the
Frame starts a fresh bias. Setup and trial evaluations never advance
the saved clock.

Read `centers`, `heights` and `widths` as immutable tuples in deposition
order. The heights are the actual deposited energies, including tempering.
For a coordinate $s$, reconstruct the bias as
$V(s)=\sum_i h_i\exp[-(s-c_i)^2/(2\sigma^2)]$. Distances use the run
length unit. Angles and dihedrals use radians. For a dihedral with
`saved.periodic=True`, wrap each difference $s-c_i$ into $(-\pi,\pi]$
and pass `periodic=saved.periodic` to the new dihedral bias. Periodic
centers must lie in $[-\pi,\pi]$. All other differences stay unwrapped.
Snapshots require a built-in distance, angle or dihedral. An aligned RMSD
also depends on its reference geometry and cannot be restored this way.

To round-trip through storage, pass the following fields by name to
`atv.bias.MetadynamicsHistory1D`. Preserve the full precision of the values.

- `centers`, `heights`, `sigma` (even for an empty history) and the initial `height`
- `temperature` in run units, `bias_factor`, `pace` and `production_calls`
- `cv_kind` (`distance`, `angle` or `dihedral`), ordered `tags` and `periodic`
- `units_style` and `reference`, either `None` or an LJ tuple
  `(identity, mass_kg, length_m, energy_j)`

The bias checks the coordinate and parameters exactly on import and the
prepared units at setup. The value derives `cv_units`, `widths` and
`phase` from these fields. After $p>0$ production calls the number of
hills is $\lfloor(p-1)/\mathrm{pace}\rfloor$. Saving the count of hills
alone loses the time until the next deposit.

## Restrain a coordinate with a harmonic window

Build with `ATV_BUILD_PATH=ON`. Select distinct atom **tags** in the order
that defines the coordinate. Each selected tag must occur exactly once
among locally owned atoms. Use a single rank. Reordering rows preserves
the selection.

```python
import atomiverse as atv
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
atoms.insert("x", np.array([2.0, 2.0, 3.0, 3.0]))
atoms.insert("y", np.array([3.0, 2.0, 2.0, 2.0]))
atoms.insert("z", np.array([2.0, 2.0, 2.0, 3.0]))
frame["atoms"] = atoms

cv = atv.bias.DihedralCV(17, 4, 81, 39)
window = atv.bias.HarmonicBias(cv, k=2.5, center=0.0)
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(window).run(frame)
print(window.last_cv(), window.last_bias_energy())  # π/2 rad, about 3.084 eV

# Leave distances between 1.25 and 2 Å free. This pair is 1 Å apart.
distance = atv.bias.DistanceCV(17, 4)
band = atv.bias.HarmonicBias(distance, k=2.0, lower=1.25, upper=2.0)
atv.Evaluate(units="metal").set_evaluator(band).run(frame)
print(band.last_bias_energy())  # 0.0625 eV

# An upper wall alone allows the pair to come arbitrarily close.
wall = atv.bias.HarmonicBias(distance, k=2.0, upper=1.5)
group = atv.bias.HarmonicWindows([wall, window])
atv.Evaluate(units="metal").set_evaluator(group).run(frame)
print(group.windows[0].last_bias_energy())  # 0.0 eV
```

Use `atv.bias.DistanceCV(17, 4)` for a distance or `atv.bias.AngleCV(17, 4, 81)`
for the angle at tag 4. Each bond uses the minimum image. Zero lengths
and undefined torsion planes raise errors. Collinearity is judged from the
stored coordinates and their lattice translations. Exactly collinear bonds give
an angle of 0 or π and zero gradient. A small bend defines a plane and
can produce a finite restoring force even very close to π. A planar
torsion with two defined planes is valid.

The window adds $k(ξ-ξ_0)^2/2$ to the energy. Use a positive `k` in run
energy per squared coordinate unit. In metal units the coordinate and
`center` use Å for distance or radians for angles and torsions. The signed
torsion lies in (−π, π]. Exactly planar trans gives +π even when the
plane is tilted or a bond crosses a periodic boundary. Coplanarity is
judged from the stored coordinates and their lattice translations. A
small displacement out of the plane can change the sign. A value just above −π can round to −π. The difference from the
center is direct by default, so opposite sides of the cut can be nearly 2π apart.

For example, continue with the four tags above and move the last atom
through trans. The window and hills below use the nearest displacement
in (−π, π], choosing +π at an exact half turn. The energy has a cusp at
that tie. If subtraction rounds a nearby displacement to a half turn,
the force keeps the direction of the shorter arc. For example, with a
center of π, a small positive torsion gives a negative displacement.
The measured `last_cv()` still changes sign across trans.

```python
frame["atoms"]["y"][3] = 1.0
frame["atoms"]["z"][3] = 2.25
window = atv.bias.HarmonicBias(cv, k=2.5, center=-3.0, periodic=True)
atv.Evaluate(units="metal").set_evaluator(window).run(frame)
print(window.last_cv(), window.last_bias_energy())

hills = atv.bias.Metadynamics1D(cv, 0.1, 0.25, 300, pace=1, periodic=True)
md = atv.md.MD(dt=0.0, units="metal")
md.set_evaluator(hills)
md.run(frame, 2)
frame["atoms"]["z"][3] = 1.75
md.run(frame, 0)
assert hills.n_hills() == 1
print(hills.last_cv(), hills.last_bias_energy())
```

For a flat bottom, replace `center` with `lower` and `upper`. Omit
either bound for a single wall. Inside the interval and at its endpoints
the energy and force vanish. Outside it, let $d$ be the coordinate minus
the violated bound. The energy is $kd^2/2$ and the force on atom $i$ is
$-kd\nabla_i ξ$. Bounds on a signed torsion always use direct
differences. Only a point restraint can wrap across the cut.

Each window copies its CV. Register multiple windows with repeated
`set_evaluator` calls to add their energies, forces and virials. For dynamics
use `md.set_evaluator(window)` on an `atv.md.MD` driver with an integrator.
After a run, `last_cv()` and `last_bias_energy()` describe the last
evaluation of that window. The Frame reports the combined results.
For many distances, angles or torsions, register a single
`atv.bias.HarmonicWindows` as in the example. It resolves the selected
tags together. The read-only tuple `group.windows` keeps the original
windows in order, including repeats. Each evaluation updates their
individual readings. Register RMSD windows and custom C++ biases separately.

### Restrain a smooth contact count

Use a coordination window when you want to favor a number of contacts
without choosing which neighbors must supply them. Set the two lowest bits
of the nonnegative integer (`numpy.uint64`, at most $2^{31}-1$) `atoms.group_mask` column. A value of 1 selects
group A, 2 selects B, 3 selects both and 0 selects neither. Higher bits do
not affect the count. Both groups need a member. The same atom can be the
only member of both, in which case the count is zero.

For each distinct unordered pair joining A and B, take its nearest periodic
distance \(r\). Overlapping groups count the pair once. For switch onset
\(a\), cutoff \(b\) and \(t=(r-a)/(b-a)\), the pair weight is

\[
s(r)=\begin{cases}
1 & r\le a,\\
1-10t^3+15t^4-6t^5 & a<r<b,\\
0 & r\ge b.
\end{cases}
\]

The first two derivatives vanish at each end. The dimensionless sum
\(C=\sum s(r)\) gives the energy \(U=k(C-C_0)^2/2\). In the switch,
\(s'=-30t^2(1-t)^2/(b-a)\), so a pair with displacement
\(\mathbf d=\mathbf r_i-\mathbf r_j\) contributes
\(-k(C-C_0)s'\mathbf d/r\) to atom \(i\) and the opposite force to atom
\(j\). The virial uses that same image displacement. Outside the switch
the force is zero, including at coincidence.

Here the atoms are 5 Å apart across the periodic face, halfway through
the switch. The resulting half contact costs 0.703125 kcal/mol. The MD
example uses only the restraint so its effect is easy to see. Add the
physical interaction terms with further `set_evaluator` calls for production.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 39.948))
atoms.insert("group_mask", np.array([1, 2], dtype=np.uint64))
for axis in "xyz":
    atoms.insert(axis, np.array([1.25, 26.25]) if axis == "x" else np.full(2, 5.0))
    atoms.insert("v" + axis, np.zeros(2))
frame["atoms"] = atoms

cv = atv.bias.CoordinationCV(2.5, 7.5)
window = atv.bias.HarmonicBias(cv, k=2.5, center=1.25)
driver = atv.Evaluate(units="real")
driver.set_neighbor(atv.neighbor.NeighborList(7.5, 0.6))
driver.set_evaluator(window).run(frame)
np.testing.assert_allclose([window.last_cv(), window.last_bias_energy()], [0.5, 0.703125])

md = atv.md.MD(units="real")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.5))
md.set_neighbor(atv.neighbor.NeighborList(7.5, 0.6))
md.set_evaluator(atv.bias.HarmonicBias(cv, k=2.5, center=1.25))
md.run(frame, 10)
print(frame.meta["energy"])
```

Use one rank and a neighbor list covering \(b\) before the skin is added.
Both distances use run length units and must satisfy \(0\le a<b\).
The center is dimensionless and the positive stiffness has run energy units.
Replicating the cell changes the total count, so the global quadratic bias
generally does not scale linearly with system size.

### Restrain the shape of a tagged subset

Use a reference Frame containing just the atoms to fit. The example
stretches a pair from 2 Å to 4 Å and leaves tag 9 outside the window.
After alignment each selected atom is 1 Å from its reference position.

```python
import atomiverse as atv
import molpy
import numpy as np


def geometry(tags, x):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("mass", np.full(len(tags), 12.0))
    atoms.insert("x", np.array(x, dtype=float))
    atoms.insert("y", np.zeros(len(tags)))
    atoms.insert("z", np.zeros(len(tags)))
    frame["atoms"] = atoms
    return frame


cv = atv.bias.RmsdCV(geometry([3, 5], [0, 2]))
window = atv.bias.HarmonicBias(cv, k=2.0, center=0.5)
current = geometry([5, 9, 3], [7, 8, 3])
atv.Evaluate(units="metal").set_evaluator(window).run(current)
print(window.last_cv(), window.last_bias_energy())  # 1 Å, 0.25 eV
```

The fit gives equal weight to every reference tag and removes translation
and proper rotation. A reflection can change the RMSD. Keep molecules
whole across periodic boundaries because the fit uses Cartesian coordinates
directly. At a perfect fit the gradient vanishes and a nonzero center
still contributes $k \xi_0^2/2$. Use Å for the center and eV/Å² for
`k` in metal units.

### Deposit hills on aligned RMSD

To bias changes of shape, give `Metadynamics1D` an `RmsdCV`. Use the
same top-level, single-rank MD setup and deposition clock as for distance.
Supply whole Cartesian coordinates at every step. The fit uses the reference
tags and does no periodic imaging. Choose a physical run style with Å as
the length unit, such as `metal`. Both `sigma` and `last_cv()` are in Å.

Here the first hill is centered on a perfect fit. Stretching the coordinates
by one eighth gives an RMSD of $\sqrt{7}/8$ Å. A zero-step call reads the
existing hill at that shape without advancing the clock.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(24.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([7, 2, 8, 4], dtype=np.int32))
atoms.insert("mass", np.ones(4))
q = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3], [-1, -2, -3]], dtype=float)
for axis, column in zip("xyz", q.T, strict=True):
    atoms.insert(axis, 10 + column)
    atoms.insert("v" + axis, np.zeros(4))
frame["atoms"] = atoms
reference = frame.copy()
bias = atv.bias.Metadynamics1D(
    atv.bias.RmsdCV(reference), height=0.1, sigma=0.25, temperature=300, bias_factor=10, pace=2
)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
md.set_evaluator(bias)
md.run(frame, 3)
for axis, column in zip("xyz", q.T, strict=True):
    frame["atoms"][axis][:] = 10 + 1.125 * column
md.run(frame, 0)
assert bias.n_hills() == 1
np.testing.assert_allclose(bias.last_bias_energy(), 0.1 * np.exp(-7 / 8))
print(bias.last_cv(), frame.meta["stress"])
```

For fitted residuals $d_i$ on $N$ selected sites and RMSD $s>0$,
stationarity of the fit gives $\nabla_i s=d_i/(Ns)$. The force is
$-V'(s)\nabla_i s$. The virial uses those same forces. Below $10^{-9}$ Å
the fit returns zero RMSD and zero gradient, even if another hill gives
a nonzero slope there. A newly deposited hill contributes its height
immediately and has zero slope at its center.

## Continuing a canonical chain

Use zero trials to score the initial state. The first call reads the Frame.
Later calls write results into the supplied Frame and continue from the
last accepted state, even if you edit or replace the Frame. Construct a
fresh MC handle to start from new coordinates.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("tag", np.array([7, 31], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
for axis, values in zip("xyz", ([1.25, 0.25], [4.0, 4.5], [4.0, 4.25])):
    atoms.insert(axis, np.array(values))
    atoms.insert("i" + axis, np.zeros(2, dtype=np.int32))
frame["atoms"] = atoms

mc = atv.montecarlo.MC(0.5, 290417, units="lj")
mc.set_neighbor(atv.neighbor.NeighborList(3, 0.3))
mc.set_evaluator(atv.potentials.pair.LJCut(1, 1, 3, energy_shift=True))
mc.set_mover(atv.montecarlo.TranslateMove(2))
for trials in (0, 1, 1):
    mc.run(frame, trials)
    print(mc.attempts(), mc.accepts(), mc.current_energy(), frame["atoms"]["ix"])
```

A rejected translation increments attempts and restores the coordinates
and periodic images. To measure forces and virial, use Evaluate on a
copy of the resolved state. The translation sampler requests energy only.

## Sample a binary composition at fixed volume

Use a semigrand ensemble when the total number of particles is fixed but
their force-field labels can change. For equal masses the momentum factors
cancel. A labelled configuration with $N_B$ sites of type B has weight

$$
\pi \propto \exp[-\beta(U-\Delta\mu N_B)],\qquad
\Delta\mu=\mu_B-\mu_A,\qquad \beta=1/(k_B T).
$$

Pick one of the $M$ A or B sites uniformly and flip its label. The reverse
proposal picks the same site with probability $1/M$. With $s=+1$ for A to B
and $s=-1$ for B to A, accept with probability

$$
\min\{1, \exp[-\beta( U' - U - s\Delta\mu)]\}.
$$

A positive difference favours B. If both labels interact identically,
$N_B$ is binomial with $p_B=1/(1+\exp(-\beta\Delta\mu))$. The variance
of the B fraction is $p_B(1-p_B)/M$. The different ways to assign labels
already supply the binomial multiplicity. Adding a population ratio to
the acceptance rule would count it twice.

Here only the first site can flip. It interacts across the periodic boundary
with a spectator of type 2. The two labels have different well depths, so
the ideal value $p_B=3/4$ need not hold.

```python
from math import log

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(8.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([0.25, 7.5, 4.0]))
atoms.insert("y", np.array([3.0, 2.0, 6.0]))
atoms.insert("z", np.array([3.0, 2.5, 6.0]))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.array([0, 2, 2], dtype=np.uint64))
frame["atoms"] = atoms

pair = atv.potentials.pair
rows = [pair.LJTypeCoeff(0, 2, 1.0, 1.0), pair.LJTypeCoeff(1, 2, 0.5, 1.0)]
mc = atv.montecarlo.MC(seed=7, units="lj")
mc.set_semigrand(temperature=1.0, delta_mu=log(3))
move = atv.montecarlo.TransmutationMove(0, 1)
mc.set_mover(move)
print(move.type_a, move.type_b)
mc.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
mc.set_evaluator(pair.LJCut(rows, 2.5, energy_shift=True))
mc.run(frame, 100)
print(frame["atoms"]["type_id"], frame.meta["energy"], frame["atoms"]["fx"])
print(mc.attempts("a_to_b"), mc.accepts("b_to_a"))
```

The mass check and the random draw require all sites on one rank or a full
replica. In C++, choose the ensemble and its mover before `build()`. A built
chain cannot switch into or out of semigrand sampling.

Each trial contributes to the sample, including a rejection. The chemical
work affects only acceptance. After rejection the driver restores the
original row and scores it again, so energy and forces describe the
configuration you keep.

## Estimate a density of states with Wang–Landau

A charged atom can occupy one site at 1 eV and two sites at 2 eV in
this uniform field. Swap sites at fixed volume and population to estimate
the relative number of configurations at each energy.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
for key, values in dict(x=[1, 2, 2], y=[1, 1, 2], z=[1, 1, 1], charge=[1, 0, 0], mass=[1, 1, 1]).items():
    atoms.insert(key, np.array(values, dtype=float))
for key in ("ix", "iy", "iz"):
    atoms.insert(key, np.zeros(3, dtype=np.int32))
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
frame["atoms"] = atoms
mc = atv.montecarlo.MC(seed=42, units="metal")
mc.set_wang_landau(0.5, 2.5, 2, min_log_growth=1)
mc.set_mover(atv.montecarlo.AtomIdentityExchangeMove(pairs=[(1, 2), (1, 3), (2, 3)]))
mc.set_evaluator(atv.md.FixEfield(-1.0, 0.0, 0.0))
mc.run(frame, 0)
mc.run(frame, 200000)
if mc.wang_landau_complete:
    low, high = mc.wang_landau_log_dos
    print(np.exp(high - low))  # about 2
else:
    print(mc.wang_landau_histogram)
```

Choose a window in the run's energy units. The lower edge is included,
the upper edge excluded, and each internal edge belongs to the higher bin.
Every bin must be reachable. In C++, install
`mc.set_outcome(ATV::cpu::mc::WangLandau{0.5, 2.5, 2, 1, 0x1p-16, 0.8, 100, 1})`
and read `mc.wang_landau().log_dos()`.

The initial evaluation seeds the current bin without counting a visit.
Each trial adds the log factor to the occupied bin, including after a
rejection. Out-of-window moves roll back. The acceptance ratio uses the
inverse density estimate and the mover's reverse-to-forward proposal
ratio. No temperature is required.

By default, the log factor starts at 1. Every 100 trials, the policy
halves it and clears the histogram if every bin has at least 80% of the
mean visits and has been visited. Short stages can freeze an inaccurate
estimate. Here `min_log_growth=1` also requires the mean visits times
the current log factor to reach one before refinement. Its default of
zero selects the flatness check alone.

At or below the terminal log factor (default 2⁻¹⁶), adaptation ends.
Sampling continues with fixed weights and a cleared histogram. Repeated
`run` calls continue the chain. Use a new MC instance to restart.
The Python properties `wang_landau_current_bin` (zero-based),
`wang_landau_refinements` and `wang_landau_log_factor` track progress.
The histogram and log density properties return independent copies.

## Translating and rotating a molecule

A bond that crosses a periodic face can place the two halves of a molecule
on opposite sides of the box. The rigid movers follow minimum-image bonds
from one site to the next before computing the mass center. A whole molecule
may span more than half a box. A ring must close in the unfolded coordinates.

This example mixes equal numbers of translation and rotation proposals
on average. The dimer starts across the x boundary. Its only energy term
is a spring at its rest length, so every rigid trial should be accepted.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("x", np.array([9.5, 0.5]))
atoms.insert("y", np.array([4.0, 4.0]))
atoms.insert("z", np.array([4.0, 4.0]))
atoms.insert("mass", np.array([1.0, 3.0]))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0], dtype=np.uint32))
bonds.insert("atomj", np.array([1], dtype=np.uint32))
bonds.insert("type_id", np.array([0], dtype=np.uint32))
frame["bonds"] = bonds

mc = atv.montecarlo
chain = mc.MC(1.0, 23, units="lj")
moves = mc.MoveSelector().add(mc.RigidTranslateMove(delta=0.3), 1)
moves.add(mc.RigidRotateMove(max_angle=np.pi / 4), 1)
chain.set_mover(moves)
chain.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
chain.run(frame, 100)
assert chain.accepts("displace") == 100
```

The first molecule's center is at $x=10.25$ in the unfolded image.
Each rotation uses a unit axis drawn isotropically and an angle uniform
in $[-\alpha,\alpha]$. Negating the angle or the common translation
inverts the proposal. Both preserve volume in configuration space.
The component probabilities and fixed move weights cancel in the reverse
ratio, so the NVT acceptance probability is $\min(1,\exp(-\Delta U/k_BT))$.
For intermolecular interactions, register a neighbor list and configure
the pair evaluator's bonded exclusions as required by the force field.

## Mixing polymer moves

Pass one `MoveSelector` to `set_mover`. Each `add(mover, weight)` gives a
relative draw weight, and each trial picks exactly one child. A selector can
contain another selector. A rejected trial consumes its draw.

```python
import atomiverse as atv

mc = atv.montecarlo.MC(seed=23)
mc.set_nvt(300)
mc.set_units("metal")
mc.set_mover(
    atv.montecarlo.MoveSelector()
    .add(atv.montecarlo.TorsionMove(paths=[(23, 24)], max_angle=0.4), weight=4)
    .add(atv.montecarlo.CBMCMove(paths=[(24, 25, 26)], trials=6, bond_sigma=1.4, bias_beta=15), weight=1)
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
| `CBMCMove` | Keep the first tag fixed and grow the rest of the path. |
| `ExtendedCBMCMove` | First and last tags fixed. Regrow the flexible interior using conditional Gaussian draws. |
| `ConRotMove` | Eight consecutive tags with a branch-free moving interior. Change one driver torsion, solve five dependent torsions, and hold the two tags at each end fixed. |
| `ParallelRotationMove` | Six consecutive tags. Change one driver torsion and solve three dependent torsions. Translate the outgoing tail while preserving its orientation. |
| `GeneralizedReptationMove` | Transfer an end bead between linear homopolymers with identical bead and bond parameters. Allow chain lengths to fluctuate with or without uniform bending angles. |
| `AtomIdentityExchangeMove` | Swap the sites of two unbonded atoms or two equivalent terminal atoms at fixed composition. |
| `VolumeMove` | Isotropic box rescaling for NPT. Use Cartesian particles with compatible molecular geometry. |

For a branched chain, `PivotMove(paths=[(42, 18)], max_angle=math.pi)`
keeps tag 42 fixed and rotates the entire fragment reached through tag 18.
The mover follows bonds across periodic boundaries. Keep each bond shorter
than half the box length so its image stays unambiguous. Supply topology
as row indices in the Frame and use stable atom tags for the path.
The runnable example in [`mc/polymer-pivot-proof/replay.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/mc/polymer-pivot-proof/replay.py)
shows how to check wrapped coordinates, image counters and rejected moves.

Both CBMC movers grow the segment one bead at a time. Each candidate uses
full-frame energy with a provisional completion of the ungrown tail. The
forward and reverse pools share the same auxiliary completion rule. The
reverse pool contains the old bead. The reference Gaussian densities and
the Rosenbluth selection probabilities enter the proposal ratio once.
Use energy evaluators whose scores are reproducible functions of the trial
state. A draw with no valid reverse candidate is rejected.

### Regrow a path with stationary branches

Select an ordered path of distinct tags. Each consecutive pair must share
exactly one bond. Extra bonds between selected tags, including a ring
closure, are invalid. By default, other atoms stay put, even when bonded to moving
beads. Their bonds can stretch and their interactions contribute to the
trial energy. Use flexible bonds. A list of paths offers alternatives for
one attempt. The mover chooses one path uniformly.

Here tag 4 stays fixed while tags 1 and 2 move. For terminal growth, use
`atv.montecarlo.CBMCMove([(0, 1, 2)], 4, 0.5, 1.0)` instead. Tag 3 then stays fixed
as another off-path neighbor. The example uses reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 4.0, 5.0, 6.0, 4.0]))
atoms.insert("y", np.array([4.0, 4.0, 4.0, 4.0, 5.0]))
atoms.insert("z", np.full(5, 4.0))
atoms.insert("mass", np.ones(5))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1, 2, 1], dtype=np.uint32))
bonds.insert("atomj", np.array([1, 2, 3, 4], dtype=np.uint32))
bonds.insert("type_id", np.zeros(4, dtype=np.uint32))
frame["bonds"] = bonds

mc = atv.montecarlo.MC(1.0, 191, units="lj")
mc.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
mc.set_mover(atv.montecarlo.ExtendedCBMCMove([(0, 1, 2, 3)], 4, 0.5, 1.0))
mc.run(frame, 10)
print(mc.accepts(), mc.current_energy(), frame["atoms"]["y"][4])
```

### Move side trees with their attachment sites

Set `move_branches=True` on either mover to preserve the shape of every
side tree attached to a moving bead. Each trial translates the tree by
its bead's displacement, including periodic image changes. Trees on
fixed anchors stay put. A moving tree must have exactly one attachment
to the selected path. Cycles, duplicate bonds and connections to a
second path bead raise an error before any coordinates change.

Using the frame above, tag 4 now follows tag 1. In terminal growth
with path `(0, 1, 2)`, tag 3 would also follow tag 2.

```python
move = atv.montecarlo.ExtendedCBMCMove([(0, 1, 2, 3)], 4, 0.5, 1.0, move_branches=True)
mc = atv.montecarlo.MC(1.0, 191, units="lj")
mc.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
mc.set_mover(move)
mc.run(frame, 1)
if move.last_proposal is not None:
    print(mc.accepts(), move.last_proposal["log_ratio"])
```

The read-only `last_proposal` property returns a snapshot even after a
Metropolis rejection. It returns `None` before the first attempt or when
a pool cannot produce a proposal. Reshape `forward` and `reverse` to
`(-1, trials)` for one row of probabilities per moving path bead.
`chosen` gives zero-based forward indices. Reverse index zero represents
the old bead. `log_forward` and `log_reverse` give the natural logarithms
of the unshifted weight sums per bead. `log_ratio` is the log reverse
over forward proposal density, before the physical energy correction.

### Closure moves

Use `all_roots=True` to draw uniformly from all admissible closures for a
given driver rotation. ConRot fixes both end pairs. Parallel rotation
translates the entire outgoing component without rotating it. Both moves
preserve backbone bond lengths and bends. A solution that changes the
nearest periodic image of a bond is excluded before counting.

The mover also solves the reverse problem with the opposite driver angle.
It must recover the initial geometry exactly once. Singular or unresolved
closures and empty sets leave the frame unchanged. For example, a tangent
intersection has no regular proposal density. ConRot can also reject a
trial if the search reaches its subdivision limit.

Topology-changing moves require a target ensemble over both coordinates and
bond graphs. `GeneralizedReptationMove` samples the Boltzmann weight of the
specified Hamiltonian over allowed labeled bond graphs. It conserves the
number of chains and beads, and retains a minimum of two beads per chain.
Combine it with components whose applicability survives the bond change.

### Exchange tails between fixed interphase anchors

Use `atv.montecarlo.InterchainBridgeMove(search_radius, min_exit_angle=0.0)`
to change which labelled polymer tails connect across an interphase.
For a path H–L–P–Q–R–T, mark P with 1 and Q with 2 in the unsigned
`atoms.group_mask` column. All other beads have value 0. The move cuts two
P–Q bonds and connects each P to the other Q. Only the four marked beads
move. H, L, R, T and any longer outer segments remain fixed.

Supply at least two marked linear homopolymers with the same number of
beads on either side of their cuts. Use identical beads, a single bond
type, and either no angles or one uniform bend at every interior bead.
Leave unselected chains entirely unmarked. Rings, branches, dihedrals,
impropers and varying topology annotations are unsupported. Use a neighbor
list covering the positive search radius in run length units. Keep this
radius below half each periodic face height. The minimum exit angle
Q–R–T is in radians in $[0,\pi)$. Start with admissible exit angles.
Read the configured values from the read-only properties
`move.search_radius` and `move.min_exit_angle`.

```python
import atomiverse as atv
import molpy
import numpy as np

path = np.array(
    [
        [0, 0, 1],
        [0, 0, 0],
        [5 / 12, 0.909059342886309, 0],
        [13 / 12, 0.60349317721024, -0.679841800678349],
        [1.5, 0, 0],
        [3.5, 0, 1],
    ]
)
xyz = 8 + np.vstack([path, path - [0.3, 0, 0]])
frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
for axis, values in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, values.copy())
atoms.insert("mass", np.ones(12))
atoms.insert("group_mask", np.array([0, 0, 1, 2, 0, 0] * 2, dtype=np.uint64))
frame["atoms"] = atoms
for name, keys in [("bonds", "ij"), ("angles", "ijk")]:
    starts = np.array([i for i in range(12) if i % 6 <= 6 - len(keys)], dtype=np.uint32)
    block = molpy.Block()
    for offset, key in enumerate(keys):
        block.insert("atom" + key, starts + offset)
    block.insert("type_id", np.zeros(len(starts), dtype=np.uint32))
    frame[name] = block

move = atv.montecarlo.InterchainBridgeMove(0.5, min_exit_angle=np.pi / 2)
mc = atv.montecarlo.MC(1.0, 42, units="lj")
mc.set_neighbor(atv.neighbor.NeighborList(move.search_radius, 0.1))
mc.set_mover(move)
mc.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
mc.set_evaluator(atv.potentials.angle.Harmonic([1.0], [np.pi / 2]))
mc.run(frame, 1)
print(mc.accepts(), mc.current_energy(), move.last_proposal)
```

The sampler assigns equal prior weight to labelled graphs. Each left
path carries its six half-squared distances LP, HP, PR, LQ, PQ and RQ to
the new connection. This keeps the three bridge lengths and bends at
L, P and Q fixed even when the two original bridges differ. The bend at
R contributes to the energy and can change.

The move draws uniformly among $M_x$ unordered L pairs strictly within
the radius for which both crossed bridges are geometrically feasible.
Intersecting spheres about L, H, R gives two positions for P. Intersecting
spheres about L, P, R then gives up to two Q positions per P. Each path
draws uniformly from its $f_i$ roots after filtering exit angles and
periodic images. The inverse uses the new graph to count $M_y$ pairs and
$r_i$ roots. Empty, singular or ambiguous closures and trials without
unique recovery of the original branches leave the frame unchanged.

The six constraints have a block triangular derivative with absolute
determinant

$$
D=|(P-L)\cdot((P-H)\times(P-R))|\,
  |(Q-L)\cdot((Q-P)\times(Q-R))|.
$$

Integrating the constraint deltas gives each root weight $1/D$. The
read-only `last_proposal` reports the L tags, the two pair counts,
forward and reverse root counts and old and new determinants. Its
`log_ratio` is

$$
\log\frac{M_x f_1 f_2}{M_y r_1 r_2}
+\sum_i\log\frac{D_{i,\mathrm{old}}}{D_{i,\mathrm{new}}}.
$$

Metropolis adds $-\beta\Delta U$ once. A rejected proposal retains its
statistics. A null attempt sets `last_proposal` to `None`. To obtain
forces after sampling, run a fresh `atv.Evaluate(units="lj")` with the
same two harmonic terms on the returned frame.

### Transfer an end bead with bending angles

Supply one angle at every interior bead or omit angles entirely. Each angle
joins the two bonded neighbors with the center in `atomj`. Use one bond
type, one angle type and uniform annotations within each block. Branches,
rings, dihedrals and impropers are unsupported. Unbonded spectators stay
outside the chain selection. The example starts with a trimer and a dimer.
Connectivity columns refer to rows even when tags are sparse.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
xyz = np.array([[29.8, 5, 6], [0.7, 5, 6], [1.4, 6, 6], [8, 29.7, 6], [9, 29.4, 6]])
for key, values in zip("xyz", xyz.T):
    atoms.insert(key, values.copy())
atoms.insert("mass", np.ones(5))
atoms.insert("tag", np.array([41, 17, 81, 6, 53], dtype=np.int32))
frame["atoms"] = atoms
for name, keys, rows in [
    ("bonds", "ij", [(0, 1), (1, 2), (3, 4)]),
    ("angles", "ijk", [(0, 1, 2)]),
]:
    block = molpy.Block()
    for key, values in zip(keys, np.array(rows, dtype=np.uint32).T):
        block.insert("atom" + key, values.copy())
    block.insert("type_id", np.zeros(len(rows), dtype=np.uint32))
    frame[name] = block

mc = atv.montecarlo.MC(1.0, 191)
mc.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.8]))
mc.set_evaluator(atv.potentials.angle.Harmonic([0.4], [2.1]))
mc.set_mover(atv.montecarlo.GeneralizedReptationMove(bond_sigma=1.0))
mc.run(frame, 100)
print(mc.accepts(), mc.current_energy(), frame["angles"]["atomj"])
```

The mover draws two distinct endpoints uniformly. Same-chain pairs,
dimer donors and vectors outside the minimum image count as rejections.
With old bond vector $u$ and new Cartesian Gaussian vector $v$ of
per-axis width $\sigma$, the log acceptance exponent is
$(|v|^2-|u|^2)/(2\sigma^2)-\beta\Delta U$. Bending enters through
the energy change. An accepted transfer changes both connectivity blocks
and preserves atom tags.

### Sample all closure roots

For a linear chain, supply eight consecutive tags to `ConRotMove` or six
to `ParallelRotationMove`. This example uses the default zero-based tags.
The first move holds the two beads at each end fixed. The second translates
the outgoing chain without rotating it.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [
        [4, 4, 4],
        [5, 4, 4],
        [5, 5, 4.125],
        [6, 5, 4],
        [6, 6, 4],
        [6, 6, 5],
        [7, 6, 5],
        [7, 7, 5],
    ],
    dtype=float,
)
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

mc = atv.montecarlo.MC(1.0, seed=1, units="lj")
mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
move = atv.montecarlo.ConRotMove(paths=[list(range(8))], max_angle=0.2, all_roots=True)
mc.set_mover(move)
mc.run(frame, 1)
print(mc.attempts(), mc.attempts("displace"), mc.accepts("displace"))
print(move.forward_count, move.reverse_count, move.log_proposal_ratio)
```

To try parallel rotation, replace the mover with
`atv.montecarlo.ParallelRotationMove(paths=[list(range(6))], max_angle=0.01, all_roots=True)`.
Angles are in radians. If the forward and reverse sets contain `Nf` and
`Nr` solutions, Metropolis accepts with probability
`min(1, exp(-β ΔU) (D_old / D_new) (Nf / Nr))`. Here `D` is the absolute
determinant of the closure derivatives with respect to dependent torsions.
For example, ten forward choices and eight reverse choices multiply the
determinant ratio by 1.25.

Omitting `all_roots` follows one local solution and checks that the reverse
solve retraces it. Both counts then equal one. The read-only
`log_proposal_ratio` excludes the energy term. All three properties describe
the last valid proposal even if Metropolis rejected it and restored the
coordinates, images and energy. They return `None` before the first attempt
and after a failed closure.

### Rotate an anchored loop or tie

Use `InterphaseRotationMove` for a linear polymer between crystalline stems.
Set `atoms.group_mask` to 0 for mobile beads and to 1 or 2 for the two
lamellae. These labels describe the material. The move imposes no geometric
wall. Each uninterrupted mobile segment needs at least four beads, with
two consecutive frozen beads of the same label at each end. Equal end
labels make a loop and different labels make a tie.

This example makes one tie. Set the last two labels to 1 to make a loop.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [
        [4, 4, 4],
        [5, 4, 4],
        [5, 5, 4.125],
        [6, 5, 4],
        [6, 6, 4],
        [6, 6, 5],
        [7, 6, 5],
        [7, 7, 5],
    ],
    dtype=float,
)
atoms = molpy.Block()
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values.copy())
atoms.insert("mass", np.ones(8))
atoms.insert("tag", np.arange(8, dtype=np.int32))
atoms.insert("group_mask", np.array([1, 1, 0, 0, 0, 0, 2, 2], dtype=np.uint64))
bonds = molpy.Block()
bonds.insert("atomi", np.arange(7, dtype=np.uint32))
bonds.insert("atomj", np.arange(1, 8, dtype=np.uint32))
bonds.insert("type_id", np.zeros(7, dtype=np.uint32))
frame = molpy.Frame()
frame.box = molpy.Box.cube(30.0)
frame.meta["units_style"] = "lj"
frame["atoms"], frame["bonds"] = atoms, bonds

mc = atv.montecarlo.MC(1.0, seed=191, units="lj")
move = atv.montecarlo.InterphaseRotationMove(max_angle=0.35)
print(move.max_angle)  # Read-only rotation limit in radians
mc.set_mover(move)
mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
mc.run(frame, 100)
print(move.loop_count, move.tie_count, mc.accepts("displace"))
print(move.forward_count, move.reverse_count, move.log_proposal_ratio)
```

Use a single rank and a fixed NVT ensemble. Give each live sampler its own
mover. The mover caches windows for the first sampler and raises
`RuntimeError` if another sampler tries to use it before the first is
destroyed. Keep tags, labels, box and
bonds fixed for the run. Branches, rings and unanchored ends are invalid.
The move preserves stem coordinates and images, strand winding, backbone
lengths and consecutive bends. It never exchanges chains. A move selector
rejects combinations with movers that change connectivity.

The mover orders each chain from the endpoint with the smaller tag and
draws uniformly from all runs of four consecutive mobile beads. A segment
of $m$ mobile beads contributes $m-3$ choices but counts once in
`loop_count` or `tie_count`. Two beads on each side stay still for that
trial. The driver rotates uniformly within ±`max_angle` radians, up to π.
The target is the Boltzmann distribution in flat torsion measure conditioned
on fixed endpoint position and outgoing direction. Integrating out the five
dependent torsions gives the factor $1/D$. Complete closure uses the
acceptance rule above after excluding roots with incompatible bond images.
An empty, singular, unresolved or non-invertible closure consumes one
attempt, leaves the frame unchanged and clears all three proposal diagnostics.

## Exchange terminal sites

Pass a fixed list of tag pairs. Each tag must identify exactly one owned
atom. The mover rebuilds the tag index from the frame at setup, so a
partially populated index is valid. Each trial draws one entry uniformly and
swaps the two positions and all three image flags. Tags, types, species,
masses, charges and bonds stay on their original rows. Each terminal must
have exactly one bond to the same third atom, with matching bond types.
Two unbonded atoms qualify if neither appears in a higher-order term.

Each affected angle must contain three distinct owned atoms. Each affected
proper dihedral or improper must contain four. Repeated copies of a valid
term are allowed if exchanging the two tags preserves the type and number
of copies of every term.

Terminals can only be endpoints of angles and proper dihedrals. Reading
either path backwards counts as the same connectivity. Improper slots
keep their exact order. For example,
`(17, 41, 5, 6)` needs `(83, 41, 5, 6)` in the same improper list.
An invalid selection raises an error before either row changes.

Here the angle maps to its own reversal. The bond lengths exchange places,
so the harmonic energy stays at 2 eV and the move is accepted. The driver
scores the full trial in the stored term order. Directional coefficients,
fields or different nonbonded interactions can change the energy. The
proposal is its own inverse, so the acceptance probability is
$\min(1, \exp[-\Delta U/(k_B T)])$.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(16.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([17, 41, 83], dtype=np.int32))
atoms.insert("mass", np.array([1.0, 12.0, 2.0]))
atoms.insert("x", np.array([2.0, 4.0, 4.0]))
atoms.insert("y", np.array([4.0, 4.0, 5.0]))
atoms.insert("z", np.full(3, 4.0))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], dtype=np.uint32))
bonds.insert("atomj", np.array([1, 2], dtype=np.uint32))
bonds.insert("type_id", np.zeros(2, dtype=np.uint32))
frame["bonds"] = bonds
angles = molpy.Block()
for key, value in zip(("atomi", "atomj", "atomk", "type_id"), (0, 1, 2, 0)):
    angles.insert(key, np.array([value], dtype=np.uint32))
frame["angles"] = angles

mc = atv.montecarlo.MC(300.0, 42, units="metal")
mc.set_mover(atv.montecarlo.AtomIdentityExchangeMove(pairs=[(17, 83)]))
mc.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
mc.set_evaluator(atv.potentials.angle.Harmonic([1.0], [np.pi / 2]))
mc.run(frame, 1)
assert list(frame["atoms"]["x"]) == [4.0, 4.0, 2.0]
assert list(frame["atoms"]["y"]) == [5.0, 4.0, 4.0]
assert np.isclose(mc.current_energy(), 2.0)
```

## Measure bidirectional work

Prepare two fixed Hamiltonians and supply equilibrium samples drawn separately
at the same temperature. Pair each snapshot ID with a molpy Frame.
This example uses two illustrative dimer configurations in real units.
For CUDA, set `device = "cuda"` for both endpoints. Both potentials must
support the selected device. The CUDA Python build requires MD, minimization
or semiempirical support to expose Evaluate. The harmonic example below
requires `ATV_BUILD_MD=ON` for CUDA. When both endpoints contain only
`atv.potentials.bond.Harmonic` terms, the iterator imports each snapshot once. CUDA reuses
the bond tables for the iterator and computes both energies together.
Keep atom order, bond types and connectivity fixed across both sample sets.
Coordinates and the periodic cell may change between snapshots. Harmonic
endpoints use the shortest Cartesian bond image even in a skew cell.
Each term needs matching K and rest-length tables covering every raw bond type.
At zero distance the energy is K times the squared rest length and the
force is zero. Other evaluators run on separate copies of the snapshot. Each endpoint must
compute potential energy. The iterator ignores any energy stored on the
input and raises `ValueError` for charge-only evaluators such as `GasteigerCharges`.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.sampling import bidirectional_work
from atomiverse.units import annotate

frame = molpy.Frame()
annotate(frame, "real")
frame.box = molpy.Box.cube(32.0)
atoms = molpy.Block()
atoms.insert("x", np.array([2.0, 4.0]))
for key in ("y", "z", "mass"):
    atoms.insert(key, np.ones(2))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

other = frame.copy()
other["atoms"]["x"][1] = 3.25
samples_a = [(0, frame)]
samples_b = [(0, other)]
device = "cpu"

a = Evaluate(device, units="real").set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.5], [0.0, 0.0]))
b = Evaluate(device, units="real").set_evaluator(atv.potentials.bond.Harmonic([0.0, 1.0], [0.0, 0.0]))

for record in bidirectional_work(a, b, samples_a, samples_b, temperature=300.0):
    print(record.source, record.snapshot_id, record.energy_a, record.energy_b, record.work)
```

Use the same device, unit style, atom order, identities and bonded tables
throughout. Declare the unit style on every Frame with `annotate`. Supply tags
to distinguish otherwise identical atoms. Use a unique integer or nonempty
string ID per source. The optional `endpoint_a` and `endpoint_b` labels
default to `"A"` and `"B"`. The record retains `step` and `trajectory_id`
from Frame metadata. Each evaluation writes to a separate copy.

Forward records from A carry $(U_B-U_A)/(k_B T)$, followed by reverse records
from B with $(U_A-U_B)/(k_B T)$. Both keep the energies in A, B order.
Pass the two work series and their actual counts to an external BAR estimator.

## Measure reduced potentials for MBAR

For each equilibrium configuration $x_n$, evaluate **every** target state in
the order supplied, including targets with no samples. The configurational
reduced potential is $u_{kn}=U_k(x_n)/(k_B T_k)$
([Shirts and Chodera, 2008](https://doi.org/10.1063/1.2978177)).
In `real` units the energy is in kcal/mol and the denominator is $R T_k$
with temperature in kelvin. In `lj` units divide by the reduced temperature.
For different temperatures, reduce each energy before taking differences.

This example uses three illustrative configurations and three targets.
The last two targets share a Hamiltonian at different temperatures.

```python
from collections import Counter

import atomiverse as atv
import molpy
import numpy as np

states = []
for label, coupling in [("soft", 0.3), ("hard", 1.0)]:
    driver = atv.Evaluate(units="real")
    driver.set_neighbor(atv.neighbor.NeighborList(8.0, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJSoft(0.5, 3.0, 8.0, p=2, lambda_=coupling))
    states.append((label, driver, 300.0))
states.append(("hot", states[1][1], 350.0))


def snapshots():
    for step, (source, distance) in enumerate([("soft", 3.2), ("hard", 3.5), ("soft", 3.1)]):
        frame = molpy.Frame()
        atv.units.annotate(frame, "real")
        frame.box = molpy.Box.cube(30.0)
        frame.meta["trajectory_id"] = source + "-run"
        frame.meta["step"] = step
        atoms = molpy.Block()
        atoms.insert("x", np.array([1.0, 1.0 + distance]))
        for axis in "yz":
            atoms.insert(axis, np.ones(2))
        atoms.insert("mass", np.full(2, 12.0))
        atoms.insert("tag", np.array([1, 2], dtype=np.int32))
        atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
        frame["atoms"] = atoms
        yield source, step, frame


records = list(atv.sampling.reduced_potentials(states, snapshots()))
counts = Counter(row.source for row in records)
n_k = [counts[label] for label in records[0].state_ids]
u_kn = np.column_stack([row.reduced_potentials for row in records])
assert n_k == [2, 1, 0] and u_kn.shape == (3, 3)
print(records[0].trajectory_id, records[0].sample_id, records[0].step)
```

Each immutable record is one column of the $K$ by $\sum_s N_s$ matrix.
It retains the source, sample ID, trajectory ID, optional integer step,
ordered state IDs, temperatures, unit style and raw energies. Consume records
one at a time for long trajectories. Use nonblank strings or integers for
both IDs and keep sample IDs unique within each source and trajectory.
The source determines the count only.

Use at least two distinct nonblank state labels and fixed deterministic
evaluators in one unit style. Give each pair evaluator a neighbor list covering
its cutoff. Keep atom order, topology and any LJ reference fixed. Positions
and cell vectors may vary. Evaluation uses copies and ignores stored energies.
Reusing an evaluator at several temperatures costs one evaluation per frame.
The observable excludes momenta, pressure-volume and chemical-potential terms.
Pass the columns and counts to external analysis for free-energy estimation.

## Estimate an excess chemical potential from snapshots

`Widom.sample(frame)` tries uniform ghost insertions without changing the host.
Nonfinite coordinates raise `ValueError` without changing the totals or advancing
the random sequence. Use a complete single-species snapshot with finite float64
coordinates and a fully periodic, zero-origin orthorhombic box.
Declare `lj` units explicitly. All
lengths, energies and temperatures are reduced, with $k_B = 1$.
Every Widom model requires a finite, strictly positive temperature.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0], dtype=np.float64))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(12.0)

w = atv.montecarlo.Widom(
    temperature=298.15,
    diameter=2.0,
    n_trials=500_000,
    seed=20260723,
    potential=atv.montecarlo.WidomPotential.hard_sphere,
    device="cpu",
)
w.sample(frame)
print(w.n_insertions, w.boltzmann_avg, w.mu_ex)
```

Omit `device` for the CPU default. To run the same snapshot on a GPU with
a CUDA build, replace `device="cpu"` with `device="cuda"`. The selector
applies only to standalone sampling. Each call to `w.sample(frame)` transfers
the coordinates, updates `w.n_insertions`, `w.boltzmann_avg` and `w.mu_ex`
in place, and returns `None`. Both devices draw the same uniform sites from
MT19937-64 in x, y, z order for a given seed and box.

Here `diameter` is the minimum allowed center separation. For a cut-and-shifted
Lennard-Jones interaction, use `atv.montecarlo.Widom(temperature=1.0, epsilon=1.0,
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

### Insert one probe species into a mixture

For a typed snapshot, assign a force-field `type_id` to each host atom and
give one explicit `LJTypeCoeff` for each occupied type paired with the probe.
Either order is valid. Duplicate rows, missing rows (even for distant hosts)
and rows unrelated to the probe raise an error. No mixing rule is applied.
Register a neighbor list whose cutoff covers every interaction radius,
including any per-row override. Its skin does not count toward coverage.
The read-only properties `probe_type` and `coeffs` retain the probe ID and
the rows in input order. A row with `cutoff=None` uses the default cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np


def snapshot(positions, types=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.asarray(positions, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    if types is not None:
        atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


host = snapshot([[7, 0.5, 0.25], [0.25, 7.25, 7.5]], [0, 3])
sites = snapshot([[0.25, 0.5, 0.25], [4, 4, 4]])
row = atv.potentials.pair.LJTypeCoeff
w = atv.montecarlo.Widom(
    temperature=1.25,
    probe_type=9,
    cutoff=2.5,
    coeffs=[row(9, 0, 0.5, 0.75), row(3, 9, 1.0, 0.875, cutoff=2.0)],
    n_trials=1000,
    seed=1,
)
print(w.probe_type, [pair.cutoff for pair in w.coeffs])  # 9 [None, 2.0]
w.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
w.sample(host, sites)
print(w.trial_energies, w.trial_weights, w.trial_forces)
w.reset()
w.sample(host)
print(w.n_insertions, w.boltzmann_avg, w.mu_ex)
```

Use complete snapshots with the same periodic orthorhombic box and `lj`
units. `sample(host, sites)` uses one independent probe per site without
advancing the random sequence. It leaves both Frames unchanged. Each call
replaces the trial arrays in site order and adds all attempts to the running
mean. Use `reset()` to clear both before switching from diagnostic sites to
uniform random sampling. Only uniformly sampled sites estimate the spatial
average without additional weighting.

Each trial sums the shifted 12–6 energy over the nearest image of each host
inside its pair cutoff. Host–host energies cancel and trials never interact.
The force is the negative gradient with respect to the probe position.
At and beyond cutoff both contributions vanish. A zero well depth gives
zero energy and force even at coincidence. A positive well depth at coincidence
gives infinite energy, zero weight and three NaN force components.
An empty host needs no type column and gives unit weights.

## Temperature replica exchange

Use `Remd` to sample a cold configuration while allowing exchanges with
warmer replicas. Each slot starts from the same geometry and has its own
velocity Verlet integrator, velocity draw and CSVR thermostat. All slots
share the same physical potential. Choose `atv.potentials.pair.LJCut`,
`atv.potentials.bond.Harmonic` or both. Each `set_evaluator` copies the
settings and replaces only the term of that kind. The order is immaterial.

For LJ, call `set_neighbor` with a cutoff covering every pair cutoff.
Each slot builds its own list. The skin defaults to the run style's value.
Scalar and typed coefficients, special weights, energy shifts and tail
corrections have the same meaning as in MD. For harmonic bonds, supply a
nonempty bonds block with zero-based endpoint rows and positive
coefficients for each raw `type_id`.

Supply finite positive masses for all atoms. Each bond must have a finite,
nonzero minimum-image length. Invalid inputs and nonfinite replica energies
abort the call before it writes results to the Frame.

This dimer uses metal units. Both time arguments are in ps, temperatures
are in K and the energy is in eV. The spring energy is
\(2.5(r-4)^2\) for a distance in Å. The bonded pair also feels half
the shifted LJ interaction.

```python
import atomiverse as atv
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

run = atv.md.Remd([200, 600, 1800, 5400], dt=0.001, steps_per_exchange=800, seed=7, thermostat_tau=0.1, units="metal")
run.set_evaluator(atv.potentials.bond.Harmonic([2.5], [4.0]))
run.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5, s12=0.5))
run.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
run.run(frame, n_exchanges=1)
run.run(frame, n_exchanges=3, continue_run=True)
assert run.exchange_attempts == 6
for slot, walker in enumerate(run.assignment):
    state = run.replica(slot)
    print(slot, walker, state.meta["energy"])
cold = run.replica(0)
print(run.exchange_accepts, frame.meta["energy"], cold["atoms"]["fx"])
```

Choose at least two strictly increasing positive temperatures. Starting
with slots (0, 1), (2, 3), …, alternate with (1, 2), (3, 4), … after each
MD interval. A two-slot ladder has no pair on the second round.

The [Sugita–Okamoto rule](https://doi.org/10.1016/S0009-2614(99)01123-9)
accepts with probability
\(\min(1, \exp[(\beta_i-\beta_j)(U_i-U_j)])\), where
\(\beta_i=1/(k_B T_i)\) and \(U_i\) is the full potential energy.
Incoming velocities scale by \(\sqrt{T_{\rm new}/T_{\rm old}}\), so the
two kinetic contributions to the log probability exchange places and the
joint Jacobian is one. Forces and images follow the configuration by atom tag.

Calling `run` on the same unchanged output Frame continues the thermostat
states, random streams, alternating schedule, assignment and cumulative
counters. Edits to simulation inputs raise `ValueError`. A different Frame
starts from the seed with an identity assignment. Use `continue_run=True`
to require continuation or `continue_run=False` to force a fresh start. A successful setter or a propagation failure during
continuation requires a fresh start. A rejected setter leaves the settings, slots and counters intact.
For example, `set_neighbor` raises `ValueError` for a negative skin and
`RuntimeError` for a negative or nonfinite cutoff or a nonfinite sum of
cutoff and skin. For scalar `LJCut`, `set_evaluator` requires nonnegative
epsilon and positive sigma and cutoff. These values and the special
weights must be finite or the setter raises `ValueError`. The run checks
list coverage and the bond types present in the Frame.
After a successful run, `replica(i)` returns an independent
copy in input order and units, including the physical velocities and forces.
Slots are numbered from zero in increasing temperature order.
The read-only `assignment` property returns a new list. Entry `i` is the
original walker now in slot `i`. Each accepted exchange swaps two entries.
Snapshots survive later rounds. Reading before a successful run or outside
the ladder raises `IndexError`.

The input Frame receives the
coldest slot's coordinates in input order and its serializable metadata,
including potential energy and the configurational virial (`stress`).
The kinetic energy and kinetic tensor describe the replica after CSVR and
exchange rescaling. Accumulated thermostat work stays with its temperature
slot, so `conserved` is the sum of the final potential, kinetic and bath
energies and may jump at an exchange. The Frame's velocities, forces and box retain their
input values. Use `replica(0)` for the corresponding dynamical state.


## Compare two couplings at fixed coordinates

Use `SoftCorePerturbation` to measure the instantaneous change in energy
when a soft-core pair interaction changes from coupling A to B. The local
driver builds one neighbor list for both couplings at the same coordinates.
It clears the energy, forces and stress from A before evaluating B.
Pass `device="cuda"` to `SoftCorePerturbation` to keep both evaluations on
the GPU until retrieval. Omitting the keyword selects `"cpu"`.
This example uses metal units, so distances are in Å and all five returned
values are in eV. The coupling is dimensionless.

```python
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList
from atomiverse.perturbation import SoftCorePerturbation
from atomiverse.potentials.pair import LJSoft

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(50.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 3.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("mass", np.full(2, 12.0))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("atomic_number", np.full(2, 6, dtype=np.uint64))
frame["atoms"] = atoms

pair = LJSoft(epsilon=0.5, sigma=3, cutoff=8, alpha=0.5, p=1)
window = SoftCorePerturbation(pair, NeighborList(8, 0.3), units="metal")
result = window.run(frame, lambda_a=0, lambda_b=1)
print(result.energy_a, result.energy_b, result.delta_energy)
print(result.derivative_a, result.derivative_b)
```

Here `delta_energy` is U(B) − U(A), about 0.00554636 eV. The derivatives
are dU/dλ at A and B. The immutable result survives later calls. The pair
coupling, Frame energy, forces and stress remain at B. Reuse the window for later
snapshots or reversed endpoints. Its pair cannot be mounted on another
driver while the window owns it. Choose a neighbor cutoff covering the pair
cutoff. A small skin suffices because the coordinates stay fixed.

Distinct sites can overlap while the softening term is positive. At zero
separation the force vanishes, but the energy and coupling derivative can
remain nonzero. At coupling 1 the softening vanishes, so an overlapping LJ
pair or two overlapping charged sites raise `RuntimeError`.

Both couplings must be finite and in [0, 1]. For p below 1 the derivative
is singular at 1, so omit that endpoint. To evaluate soft Coulomb instead,
import `CoulSoft` from the same module, supply `CoulSoft(cutoff=8, sigma_c=3)`
and include a per-atom `charge` column in elementary charges. Collect the
energy differences over an ensemble for subsequent free-energy analysis.

## Decouple a solute from its solvent

Pass `cross_only=True` to `LJSoft`, `CoulSoft`, or both on a complete local
Frame. Set the unsigned integer column `atoms.group_mask` to 1 for each
solute atom and 2 for each solvent atom. Each atom needs exactly one label.
The default (`False`) couples every pair and ignores group membership.

Python imports the labels with `kColMigrate` so they follow atoms through
spatial sorting. When constructing a C++ Frame directly, set this bit in
`ColumnSpec::flags` when inserting `atoms.group_mask`. Both terms reject
a column without it in cross-only mode.

At zero coupling the solute and solvent retain their internal interactions.
Only pairs across the two groups contribute to `dU_dlambda()`, even at full
coupling. A Frame with just one group therefore has zero derivative.
Same-group interactions always use the hard potential, so overlapping LJ
sites or overlapping nonzero charges within a group are singular at any
coupling. The cutoff applies to the original separation. Subtracting the
hard potential at the cutoff can leave a jump there for softened pairs.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(8.0)
atoms = molpy.Block()
atoms.insert("x", np.array([1.0, 2.2, 1.0, 2.2]))
atoms.insert("y", np.array([1.0, 1.0, 2.3, 2.3]))
atoms.insert("z", np.ones(4))
atoms.insert("mass", np.ones(4))
atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
atoms.insert("group_mask", np.array([1, 1, 2, 2], dtype=np.uint64))
atoms.insert("charge", np.array([0.75, -0.75, 0.5, -0.5]))
frame["atoms"] = atoms

driver = atv.Evaluate(units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(3, 0.3))
lj = atv.potentials.pair.LJSoft(0.8, 1, 3, p=2, cross_only=True)
coul = atv.potentials.pair.CoulSoft(3, 0.875, p=2, cross_only=True)
driver.set_evaluator(lj)
driver.set_evaluator(coul)
for coupling in (0, 0.375, 1):
    lj.set_lambda(coupling)
    coul.set_lambda(coupling)
    driver.run(frame)
    print(coupling, frame.meta["energy"], lj.dU_dlambda() + coul.dU_dlambda())
```

Use the same terms with local MD, or give a fresh term to
`SoftCorePerturbation` for paired endpoints. Keep the labels fixed throughout
a `switching_work` trajectory. Both `cross_only` and `lambda_` are read-only.
Change the coupling with `set_lambda` between runs.

### Thermodynamic integration across windows

For a selective build, run `python -m atomiverse config evaluate potentials neighbor --src .`
from the Atomiverse checkout root with the molpy checkout available.

For thermodynamic integration (TI), measure the energy and its derivative
at the coupling where each snapshot was sampled. Supply windows in the
order you want to read them. They can have different numbers of samples
and need no regular spacing in λ.

```python
import atomiverse as atv
import molpy
import numpy as np


def snapshot(distance):
    frame = molpy.Frame()
    atv.units.annotate(frame, "real")
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([1.0, 1.0 + distance]))
    atoms.insert("y", np.ones(2))
    atoms.insert("z", np.ones(2))
    atoms.insert("mass", np.full(2, 12.0))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    atoms.insert("charge", np.array([0.5, -0.5]))
    frame["atoms"] = atoms
    return frame


windows = [
    ("off", 0.0, 300.0, [(1, snapshot(3.1))]),
    ("middle", 0.4, 300.0, [(1, snapshot(3.2)), (2, snapshot(3.3))]),
    ("on", 1.0, 300.0, [(1, snapshot(3.0))]),
]
neighbor = atv.neighbor.NeighborList(8, 0.3)
term = atv.potentials.pair.LJSoft(0.5, 3, 8, p=2)
for row in atv.sampling.ti_windows(term, neighbor, windows, units="real"):
    print(row.state, row.sample_id, row.lambda_, row.temperature, row.units_style, row.energy, row.dU_dlambda)
```

Each window supplies a nonempty state label, λ, a finite positive
temperature and an iterable of (ID, Frame) pairs. Use integers or nonempty
strings for IDs, unique within each window. Keep atom order, charges,
topology, annotated unit style and any reduced LJ reference fixed. The
neighbor cutoff must cover the interaction. For the Coulomb contribution
replace the term with `atv.potentials.pair.CoulSoft(8, 3, p=2)`, keeping
the charge column. Each call measures one interaction.

Each immutable `TIRecord` holds the sample's energy and analytic dU/dλ
in run energy units (kcal/mol here, with temperature in K). The pair loop
accumulates both in one evaluation on a copy. Earlier Frame results and
the caller's term stay unchanged. At λ = 0 the energy vanishes but the
derivative can be nonzero. At λ = 1 use p ≥ 1 and avoid overlapping sites.
For an isothermal free energy, average dU/dλ within each equilibrium
window at the same temperature and integrate those means over λ externally.

### Two-leg absolute solvation windows

Use `atv.sampling.solvation_windows` on fixed-volume equilibrium samples to
measure all target energies and both coupling derivatives for each snapshot.
For a neutral solute S in solvent W, the Hamiltonian is

$$
U(x;c,l)=U_{SS}(x)+U_{WW}(x)+\sum_{i\in S,j\in W}[C(c)+L(l)].
$$

Both couplings describe appearance. Descending grids decouple charges first,
then sterics, $(1,1)\to(0,1)\to(0,0)$. Ascending grids visit the exact
reverse path. The join has one stream of samples. At equal standard states
with identical internal Hamiltonians the hydration free energy in this model
is $G(1,1)-G(0,0)=-\Delta G_{\rm decouple}$. A single snapshot energy
difference does not estimate this quantity.

For raw minimum-image distance $r<r_c$, set
$D_b=r^6+\alpha_b\sigma_b^6(1-b)^{p_b}$ for $b=c,l$,
$t=\sigma_l^6/D_l$ and $t_c=(\sigma_l/r_c)^6$. The shifted Beutler laws
(Beutler et al., *Chem. Phys. Lett.* **222**, 529, 1994) are

$$
C=c K q_iq_j(D_c^{-1/6}-1/r_c),\qquad
L=4l\epsilon(t^2-t-t_c^2+t_c).
$$

Here $K$ is the run's Coulomb constant and $\sigma_l$ is `sigma`. Each
intragroup pair uses both laws at unit coupling and contributes to neither
partial. For $b v(D_b)$ the partial is
$v-b v'\alpha_b\sigma_b^6p_b(1-b)^{p_b-1}$ and the force on $i$ is
$-6 b r^4 v'(\mathbf r_i-\mathbf r_j)$. Zero coupling can leave a nonzero
partial. One neighbor walk evaluates the fixed terms once and the cross
terms at each target, with work proportional to the accepted intragroup
pairs plus the number of cross pairs times the number of states.

Supply uniform positive parameters in run units and a neighbor list covering
the cutoff. The dimensionless `alpha` and `power` pairs are ordered charge,
LJ and default to (0.5, 0.5) and (2, 2). Powers must be at least one.
Use a fixed box with periodic face heights at least twice the cutoff, unique
atom tags, unchanged charges and atom order, and uint64 `group_mask`
values 1 (solute) and 2 (solvent). Both groups must be present. Each
measurement requires all atoms on one rank. Domain-decomposed frames are
unsupported. Coincident sites are singular at the hard endpoint.
This direct cutoff model excludes bonded topology, special pair exclusions,
switching, tails and reciprocal terms.

This small example reuses a geometry to show the record layout. For an
estimate, replace each stream with samples equilibrated at its source state.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atv.units.annotate(frame, "real")
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("type_id", np.zeros(4, dtype=np.uint32))
atoms.insert("mass", np.full(4, 12.0))
atoms.insert("charge", np.array([0.45, -0.45, -0.32, 0.32]))
atoms.insert("group_mask", np.array([1, 1, 2, 2], dtype=np.uint64))
atoms.insert("x", np.array([1.0, 4.4, 28.3, 29.4]))
atoms.insert("y", np.array([2.5, 3.1, 4.9, 8.3]))
atoms.insert("z", np.array([3.0, 3.6, 4.5, 3.9]))
frame["atoms"] = atoms
windows = [[(i, frame)] for i in range(5)]
records = list(
    atv.sampling.solvation_windows(
        atv.neighbor.NeighborList(8, 0.3),
        windows,
        charge_grid=(1, 0.4, 0),
        lj_grid=(1, 0.65, 0),
        epsilon=0.5,
        sigma=3,
        sigma_c=2.8,
        cutoff=8,
        temperature=300,
        units="real",
    )
)
u_kn = np.column_stack([r["solvation"]["u"] for r in records])
N_k = np.bincount([r.meta["source_index"] for r in records], minlength=5)
```

Use strictly monotone grids including both endpoints in the same direction.
Supply one iterable of (ID, Frame) pairs per state, in path order. IDs are
integers or nonempty strings unique within a source. Each yielded copy
preserves step and trajectory metadata and contains the source forces
(`fx`, `fy`, `fz`) in input order. Metadata includes `source_index`,
`sample_id`, `direction`, `temperature`, `units_style` and `thermal_energy`.
The `solvation` block lists `state`, `c`, `l`, `ss`, `ww`, `sw`, `energy`,
`dU_dc`, `dU_dl` and `u` for every target. Energies and partials here are
in kcal/mol and $u=U/(k_BT)$ is dimensionless.

For external MBAR analysis use the target-by-sample matrix and source
counts above. For BAR take signed target differences of reduced potentials
on each adjacent pair of ensembles. For TI use each sample's source row,
average the partials per source, then integrate $\langle U_c\rangle dc$
and $\langle U_l\rangle dl$ separately. Keep both partials at the join,
one for each tangent. Reversal flips the signed increments and leaves the
partials at each state unchanged.

## Measure switching work

Call `switching_work` once per trajectory. For $K$ switches, pass $K+1$
couplings in protocol order and $K$ Frames taken just before the switches.
The window evaluates both endpoints on each Frame, so the signed increment is
$U(\lambda_{i+1}, x_i) - U(\lambda_i, x_i)$. Motion between Frames contributes
no work. The sum has the run's energy units. It requires no temperature or
derivative integration.

```python
import atomiverse as atv
import molpy
import numpy as np

window = atv.perturbation.SoftCorePerturbation(
    atv.potentials.pair.LJSoft(1, 1, 3, alpha=0.5, p=2),
    atv.neighbor.NeighborList(3, 0.3),
    units="lj",
)
frames = []
for step, distance in [(10, 1.0), (20, 1.2), (30, 1.1)]:
    frame = molpy.Frame()
    atv.units.annotate(frame, "lj")
    frame.meta["trajectory_id"] = "pull"
    frame.meta["step"] = step
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    atoms.insert("x", np.array([5.0, 5.0 + distance]))
    for axis in "yz":
        atoms.insert(axis, np.full(2, 5.0))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms
    frames.append(frame)

work = window.switching_work(frames, [0, 0.5, 0.5, 1])
for switch in work.steps:
    print(switch.step, switch.increment, switch.endpoints.energy_b)
print(work.trajectory_id, work.last_step, work.total_work, work.units_style)
```

Use a common nonempty string or integer `trajectory_id` and distinct integer
`step` labels. Gaps are fine. The method reads Frames in input order and
requires the same declared run units, LJ reference, atom order, identities,
charges and bonded tables throughout. Use tags to distinguish equal atoms.
The same coupling limits apply as for `run`.

The middle switch here does zero work despite the change in distance.
Each evaluated Frame retains the energy, forces and virial at its second
coupling, even for a repeated coupling or if a later input fails.
On a frozen path the total reduces to the final energy minus the initial
energy. On a moving path the final forces describe only the final endpoint.
