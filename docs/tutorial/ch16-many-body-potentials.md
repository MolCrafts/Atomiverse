# Many-Body Potentials

Status tables: [Force Fields roadmap](../roadmap/force-fields.md).

The energy of a bond can depend on its surroundings. Metals respond to
coordination, while covalent crystals prefer particular angles. A central
pair potential cannot describe every such effect, however carefully its
parameters are adjusted.

**Learning goals.** Identify environment dependence, differentiate an
embedding energy, and design separate metallic and covalent validation cases.

**Before you begin.** Pair forces in [Molecular Dynamics](ch10-classical-md.md)
and the chain rule in [Mathematical Tools](mathematical-tools.md).

## From pairs to environments

The embedded-atom method writes

$$U=\sum_A F(\rho_A)+\frac12\sum_A\sum_{B\ne A}\phi(r_{AB}),
\qquad \rho_A=\sum_{B\ne A}f(r_{AB}).$$

$\rho_A$ is a model of the local environment, not necessarily an observable
electron density. If $F$ were linear, its contribution could be rewritten
as a pair sum. Nonlinearity is what makes embedding genuinely many-body.
For the Sutton–Chen form $F(\rho)=-\epsilon c\sqrt\rho$, positive parameters
and $\rho>0$ give $F'<0$ and $F''>0$: this function is convex.

The derivative associated with a pair includes
$\phi'(r_{AB})+[F'(\rho_A)+F'(\rho_B)]f'(r_{AB})$. Both environments respond
when the pair separation changes. Omitting either response gives an
incorrect force even when the energy formula has been implemented correctly.

Stillinger–Weber models add angular interactions. A tetrahedral angular
penalty contains $(\cos\theta+1/3)^2$, minimized near $109.47$ degrees.
This expresses a preference for a local geometry; it does not make one
parameter set transferable to all tetrahedrally bonded materials.

## Limits of pair models

### Crystal structure

For equivalent sites in a perfect monatomic crystal, the pair energy per
atom is $E/N=\tfrac12\sum_{j\ne i}\phi(r_{ij})$. Neighbor distances and
their multiplicities both matter. A simple attractive-well model often
favors highly coordinated arrangements, but there is no theorem that every
isotropic pair potential must prefer close packing.

Indeed, deliberately designed isotropic pair potentials can stabilize
diamond-like open structures; the example by Rechtsman, Stillinger, and
Torquato is listed in the references. This does not make a radial pair model
a transferable description of covalent chemistry. It shows why a useful
physical motivation should not be mistaken for an impossibility theorem.

In silicon and diamond, tetrahedral coordination motivates interactions
that explicitly depend on local geometry. A Stillinger–Weber angular term
provides one such representation. Its suitability should be tested against
the structures and deformations relevant to the proposed calculation.

### Elastic response

Elastic constants describe the curvature of energy with respect to small
strains. For a monatomic cubic Bravais lattice with central pair interactions,
the zero-temperature, zero-pressure Born elastic constants satisfy

$$C_{12}=C_{44}.$$

This Cauchy relation has specific assumptions. Pressure corrections, thermal
fluctuations, and internal relaxation in crystals with a multi-atom basis
require separate treatment. Inversion symmetry alone is not sufficient to
justify the displayed equality for every measured elastic modulus.

The room-temperature values below, from Kittel, illustrate why independent
elastic measurements are useful when assessing a potential. They should
not be treated as a temperature-matched proof of a zero-temperature identity.

| Metal | $C_{12}$ (GPa) | $C_{44}$ (GPa) | $C_{12}/C_{44}$ |
|---|---|---|---|
| Cu | 121 | 75 | 1.6 |
| Ag | 93 | 46 | 2.0 |
| Au | 157 | 42 | 3.7 |

Check the experimental conditions before you fit to such values. Matching a cohesive energy and a
lattice constant does not determine the full elastic response.

### Vacancy formation

Removing an atom requires a reference for where it goes. At zero pressure,
a common large-cell definition relative to a bulk reservoir is

$$E_v=E_{N-1}^{\mathrm{defect}}-\frac{N-1}{N}E_N^{\mathrm{bulk}}.$$

For an ideal monatomic pair crystal, let $e_b<0$ be the energy per atom
relative to separated atoms. The incident pair sum at one equivalent site
is $2e_b$. Removing that atom without relaxing any remaining coordinates
therefore gives $E_{N-1}^{\mathrm{unrelaxed}}=E_N-2e_b$, and the definition
above yields $E_v^{\mathrm{unrelaxed}}=-e_b=E_{\mathrm{coh}}$ in the
appropriate bulk limit.

The qualification *unrelaxed* matters. Atomic and cell relaxation, finite
cell interactions between defects, and reservoir conventions can change the
comparison. There is no universal relaxed-vacancy-to-cohesive-energy ratio
for all metals. In an embedding model, removal also changes the environment
energy of neighboring atoms. Vacancy formation therefore provides a useful
test beyond reproducing the bulk cohesive energy.

## Implementation scope

The theory of EAM and angular potentials is distinct from the capabilities
of a particular implementation. Element coverage, MPI, CUDA and parameter
loading are stated on the
[many-body potentials method page](methods/md-manybody-potentials.md#scope).

## Practice plan

Use two different materials because they expose different model responses.

1. For Sutton–Chen copper, scan the lattice constant of a periodic fcc sample.
   Report energy per atom, the parameter set, and the cutoff. Distinguish
   quantities used in fitting from genuinely independent validation targets.
2. Remove one atom from a converged bulk cell. Evaluate the unrelaxed vacancy
   energy with the stated bulk reference, then relax the defect and repeat
   at larger cell sizes. Do not compare these two quantities as if they were
   the same observable.
3. For Stillinger–Weber silicon, perturb a bond length and a bond angle.
   Compare diamond and a competing structure at specified density; then
   distinguish that fixed-density test from a comparison of separately
   relaxed phases at equal pressure.
4. Check forces at nonsymmetric configurations using several finite-difference
   displacements. Symmetry can cancel errors and hide a missing contribution.

Record the original and perturbed configurations so that a failed test can
be reproduced.

## Embedding energy

### Model functions

EAM (Daw & Baskes, *Phys. Rev. B* **29**, 6443, 1984) starts from a result of
density-functional theory: the energy of an impurity embedded in a host is, to a
good approximation, a **function of the host electron density at the impurity site**.

Now treat *every* atom as an impurity embedded in the electron density created by
all the others:

$$
E = \underbrace{\sum_i F(\rho_i)}_{\text{embedding}}
  + \underbrace{\tfrac{1}{2}\sum_i\sum_{j\ne i}\phi(r_{ij})}_{\text{pair contribution}},
\qquad
\rho_i = \sum_{j \ne i} f(r_{ij}).
$$

The three supplied functions are the pair term $\phi(r)$, the environment
contribution $f(r)$, and the embedding term $F(\rho)$. The local quantity
$\rho_i$ is constructed by summing $f$ over neighbors; it is not a fourth
independent function or necessarily a directly measurable electron density.

**Everything hinges on $F$ being nonlinear.** If $F(\rho) = a\rho$ were linear, then
$\sum_i F(\rho_i) = a\sum_i\sum_j f(r_{ij})$ — a sum over pairs, and EAM would collapse
back into a pair potential. It is the **curvature** of $F$ that makes the energy
many-body: it makes the cost of a bond depend on how many other bonds the atom
already has.

$F=-\epsilon c\sqrt{\rho}$ is convex for positive parameters and density:
$F''>0$ while $F'<0$. Additional neighbors provide diminishing embedding
binding. This environment dependence removes some restrictions of central
pair models, but vacancy energies, elastic relations, and structural
stability still require validation for the chosen parameterization.

### The Sutton–Chen form

Atomiverse has the analytic **Sutton–Chen** parameterization (*Philos. Mag. Lett.*
**61**, 139, 1990), a long-range Finnis–Sinclair form:

$$
\phi(r) = \varepsilon\left(\frac{a}{r}\right)^{n}, \qquad
f(r) = \left(\frac{a}{r}\right)^{m}, \qquad
F(\rho) = -\varepsilon\, c\, \sqrt{\rho}.
$$

The square root is the nonlinearity, and it has a real physical pedigree: in a
tight-binding picture the bond energy of an atom scales as the square root of its
coordination (the band width scales as $\sqrt{Z}$), which is precisely
$F \propto -\sqrt{\rho}$. Finnis and Sinclair derived it that way; Sutton and Chen
gave it a convenient long-range analytic form.

Copper (`cpu/potentials/eam_data/eam_tables.h`):

| $n$ | $m$ | $\varepsilon$ (eV) | $c$ | $a$ (Å) |
|---|---|---|---|---|
| 9 | 6 | 1.2382 × 10⁻² | 39.432 | 3.61 |

### Running it

`cpu::EAM` needs a registered neighbor list, like every short-range style;
without one `build()` throws. The list cutoff must cover the EAM cutoff.

```cpp
#include "atomiverse/cpu/potentials/eam.h"

const double cutoff = 10.0;  // (Å)

cpu::md::MD sim;
sim.set_units("metal");                                     // eV, Å, ps
sim.set_neighbor(cpu::NeighborList<>{cutoff, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{0.001});         // 1 fs
sim.set_evaluator(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"}, cutoff});
sim.build();
sim.run(frame, 1000);
```

`EAMPotential(molrs::Element, name)` looks up a built-in
table and throws on an element or parameterization it does not have.

A note on the cutoff. Sutton–Chen is a **power law** — it has no intrinsic range, so
the cutoff is a convergence parameter you own. The pair term is shifted to zero at the
cutoff. It matters; see the results below.

### One-site concentration-dependent alloys

The first two labels of a `cdeam` file designate A and B. Map both labels
exactly once by atomic number. The order of Frame rows and the force-field
type IDs have no effect on the mapping. Supply the full file in metal units
(eV and Å), including the setfl tables through $r\phi$, an optional
`#` comment and the polynomial degree followed by coefficients in ascending
powers. Ordinary alloy files lack this trailer.

In the one-site model of Stukowski, Sadigh, Erhart and Caro
(*Modelling Simul. Mater. Sci. Eng.* **17**, 075005, 2009, Eq. 21),
each site's fraction of density from B is $x_i=b_i/\rho_i$, where
$b_i=\sum_{j\in B}f_j(r_{ij})$. An A–B bond with two nonzero densities
has weight $w_{ij}=[h(x_i)+h(x_j)]/2$. All other bonds have unit weight.

$$
E=\sum_i F_i(\rho_i)+\sum_{i<j}w_{ij}\phi_{ij}(r_{ij}).
$$

Let $S_i$ sum the unweighted $\phi_{ij}$ over A–B bonds with **both**
densities nonzero. A unit-weight bond with a zero-density endpoint
contributes no composition derivative at either site. For an active A or B site define
$q_i=S_i h'(x_i)/(2\rho_i)$ and $u_i=F'_i-x_i q_i$. In the force
pass the coefficient of $f'_j$ is $u_i+q_i$ for a B donor and $u_i$
otherwise. Thus like bonds also carry a composition force. Zero-density
sites use only $F'_i$ and still contribute $F_i(0)$. Above the last density knot $\rho_m$,
the embedding continues linearly as $F_i(\rho_m)+F'_i(\rho_m)(\rho_i-\rho_m)$
so that its energy and force have the same slope convention.

If the cutoff exceeds the last radial knot $r_m$, the donor densities and
the tabulated product $r\phi$ stay constant for $r_m < r < r_c$. The pair
potential there is $\phi(r)=r_m\phi(r_m)/r$, with derivative $-\phi(r)/r$.
At $r_m$ the force uses the slope from inside the grid. Pairs at or beyond
the file cutoff $r_c$ contribute nothing. This format uses the one-site average,
which differs from evaluating $h$ at the mean fraction.

Run this periodic dimer from the repository root with the synthetic test
table. Substitute a fitted one-site table for material calculations.

```python
from pathlib import Path

import molpy
import numpy as np
import atomiverse as atv

text = Path("tests/data/synthetic.cdeam").read_text()
term = atv.potentials.EAM(text, {26: "Fe", 24: "Cr"}, format="cdeam")
frame = molpy.Frame()
frame.box = molpy.Box.cube(16)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("atomic_number", np.array([26, 24], dtype=np.uint64))
atoms.insert("mass", np.array([55.845, 51.996]))
atoms.insert("x", np.array([1.0, 14.5]))
atoms.insert("y", np.array([2.0, 2.0]))
atoms.insert("z", np.array([3.0, 3.0]))
frame["atoms"] = atoms
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

The result includes embedding in both `energy` and `energy_pair` (eV).
For dynamics, pass the same term and a covering neighbor list to
`atv.md.MD` with metal units and a velocity Verlet integrator.

### Results — copper

The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/manybody-potentials/REFERENCE.md) scans the fcc lattice constant, refines the minimum
parabolically, and compares against the two properties Sutton and Chen *fitted* to:

| Quantity | Atomiverse | Reference | Error |
|---|---|---|---|
| Lattice constant $a_0$ | 3.6121 Å | 3.61 Å | **0.06 %** |
| Cohesive energy $E_{\text{coh}}$ | 3.483 eV/atom | 3.54 eV/atom | 1.6 % |

The reported lattice constant is a useful consistency check for this fitted
model. Agreement of one property does not establish that every parameter,
force, or implementation detail is correct.

The cutoff sequence below shows increasing binding for this example. In the
Sutton–Chen model, truncation removes both positive pair contributions and
negative embedding contributions. Their balance, rather than the sign of
one term alone, determines the net energy error. Study the actual cutoff
sequence instead of assuming a universal monotonic trend.

| Cutoff (Å) | $E_{\text{coh}}$ (eV) | Deficit |
|---|---|---|
| 5 | 3.3725 | −4.7 % |
| 8 | 3.4651 | −2.1 % |
| 10 | 3.4828 | −1.6 % |

These values approach the quoted bulk reference as the cutoff
increases. They motivate a convergence study, but three values
do not establish the infinite-cutoff limit. If a trend differs, investigate
the state, units, parameterization, truncation convention, and numerical
implementation before assigning a unique cause.

## Angular-dependent alloys

Two neighborhoods can have the same radial density and different bond angles.
The [angular-dependent potential of Apostol and Mishin](https://doi.org/10.1103/PhysRevB.83.054116)
adds a vector and a symmetric tensor to the embedding model. For an atom of
species $a$ and neighbors of species $b$, write $d=x_i-x_j$ using the periodic
image of $j$, with $r=|d|$. Then

$$
\rho_i=\sum_j f_b(r),\qquad \mu_i=\sum_j u_{ab}(r)d,\qquad
\Lambda_i=\sum_j w_{ab}(r)dd^T,\qquad Q_i=\Lambda_i-I\,\mathrm{tr}(\Lambda_i)/3,
$$

$$
E_i=F_a(\rho_i)+\tfrac12\sum_j \phi_{ab}(r)
+\tfrac12|\mu_i|^2+\tfrac12 Q_i:Q_i .
$$

Each full neighbor row gives one site's energy and its gradient. The
derivative of the last term is $Q_i:d\Lambda_i$, since $Q_i$ has zero trace.
Applying each bond gradient to both ends counts both site derivatives and
one pair force. The work grows linearly with the number of listed neighbors.

Supply the text of an ADP file in metal units and map each Frame atomic number
to a distinct element label. The file starts with three comment lines, the
element count and labels, then $N_\rho,\Delta\rho,N_r,\Delta r,r_c$.
Each element has a metadata record, embedding table and donor density.
Three lower triangles follow in order, for $r\phi$, $u$ and $w$. Only the
first is divided by distance. Cubic Hermite interpolation continues the
first interval for negative density and uses the final value and slope above
the last knot. Choose tables covering the intended density range. Only bonds
with $0<r<r_c$ contribute. Coincident sites raise an error.

This example uses a small synthetic table from the repository root. Replace
it with a fitted alloy file for physical calculations.

```python
from pathlib import Path

import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.box = molpy.Box.cube(16)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("atomic_number", np.array([13, 29], dtype=np.uint64))
for key, values in zip("xyz", ([1.0, 14.25], [6.0, 6.0], [7.0, 7.0])):
    atoms.insert(key, np.array(values))
frame["atoms"] = atoms

text = Path("tests/data/synthetic.adp").read_text()
term = atv.potentials.ADP(text, {13: "Al", 29: "Cu"})
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["fx"], frame.meta["stress"])
```

The whole energy enters both `energy` and `energy_pair` in eV. Forces are
in eV/Å. The configurational virial in `stress` is in eV, ordered xx, yy, zz,
xy, xz, yz. The same term and neighbor list work with local `atv.md.MD`
in metal units. Provide masses and velocities on the Frame for dynamics.

## Angular interactions

EAM fixes metals, where bonding is non-directional and the environment enters through
a scalar density. It does *not* fix silicon. A tetrahedral $sp^3$ network is held
together by bonds with **directions**, and no function of $\rho_i$ alone can encode
"109.47° between neighbours".

Stillinger and Weber (*Phys. Rev. B* **31**, 5262, 1985) took the direct route: add a
term that depends explicitly on the **angle** at each atom.

$$
E = \sum_{i<j}\phi_2(r_{ij}) \;+\; \sum_i \sum_{j<k} \phi_3(r_{ij}, r_{ik}, \theta_{jik})
$$

$$
\phi_2(r) = A\varepsilon\left[B\left(\frac{\sigma}{r}\right)^{p} - \left(\frac{\sigma}{r}\right)^{q}\right] \exp\!\left(\frac{\sigma}{r - a\sigma}\right)
$$

$$
\phi_3 = \lambda\varepsilon\,\bigl(\cos\theta_{jik} - \cos\theta_0\bigr)^{2}\,
        \exp\!\left(\frac{\gamma\sigma}{r_{ij} - a\sigma}\right)
        \exp\!\left(\frac{\gamma\sigma}{r_{ik} - a\sigma}\right)
$$

Read $\phi_3$ as an **energy penalty for having the wrong bond angle**. It is zero when
$\theta = \theta_0$ and positive otherwise, with $\cos\theta_0 = -1/3$, i.e.
$\theta_0 = 109.47°$ — the tetrahedral angle. The two exponentials switch the penalty
off smoothly as either leg leaves the cutoff.

Note the cutoff behaviour: both terms contain $\exp[\sigma/(r - a\sigma)]$, which
$\to 0$ as $r \to a\sigma$ from below. The potential and **all its derivatives** vanish
identically at $r = a\sigma$. Unlike Sutton–Chen, there is no truncation error at all —
the cutoff is exact, and $a\sigma = 3.7712$ Å *is* the model.

Silicon (`potentials/internal/sw_tables.h`):

| $\varepsilon$ (eV) | $\sigma$ (Å) | $A$ | $B$ | $p$ | $q$ | $a$ | $\lambda$ | $\gamma$ | $\cos\theta_0$ |
|---|---|---|---|---|---|---|---|---|---|
| 2.1683 | 2.0951 | 7.049556277 | 0.6022245584 | 4 | 0 | 1.80 | 21.0 | 1.20 | −1/3 |

### Running it

```cpp
#include "atomiverse/cpu/potentials/sw.h"

const cpu::SWPotential pot{molrs::Element::Si, "stillinger-weber"};

cpu::md::MD sim;
sim.set_units("metal");                              // required by StillingerWeber
sim.set_neighbor(cpu::NeighborList<>{pot.cutoff(), 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{0.001});  // 1 fs
sim.set_evaluator(cpu::StillingerWeber{pot});
sim.build();
sim.run(frame, 1000);
```

The cutoff comes from the potential (`pot.cutoff()` = $a\sigma$) rather than from you,
because for SW it is not a convergence knob — it is a defined property of the model.

### Tabulated angular energies and torques

Use `angle_tables` to give the complete angular penalty $U$ in eV
(Scherer and Andrienko, *PCCP* **20**, 22387–22394, 2018).
The pair term stays unchanged and $\phi_3 = g_{ij}(r_{ij}) g_{ik}(r_{ik}) U(\theta)$,
where each $g$ is the radial exponential above. Include any strength factor in $U$.
This example uses $U(t)=0.001(t-100)^2$ for the angle $t$ in degrees.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("x", np.array([4.0, 6.3, 4.0]))
atoms.insert("y", np.array([4.0, 4.0, 6.3]))
atoms.insert("z", np.full(3, 4.0))
frame["atoms"] = atoms

row = ([0, 90, 180], [10, 0.1, 6.4], [0.2, 0.02, -0.16], 129, "spline", (-0.002, -0.002))
sw = atv.potentials.StillingerWeber("Si", angle_tables={("Si",) * 3: row})
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
driver.set_evaluator(sw).run(frame)
print(frame.meta["energy_pair"])
```

Each row supplies strictly increasing angles from 0 to 180 degrees inclusive,
energies, signed torques $Q=-dU/dt$ in eV/degree, the number of uniform points
(at least two), the lookup mode, and the two end slopes of $Q$ in eV/degree².
Use `None` for end secants. Both `"linear"` and `"spline"` first resample clamped
cubics onto the uniform grid. They interpolate energy and torque independently,
so check that the samples agree and use sufficient resolution for dynamics.
At exactly 0 and 180 degrees only radial forces remain.

Supply all ordered triples for the chosen parameter set. For `"GaN"` the keys
use `"Ga"` and `"N"` and the Frame needs atomic numbers 31 and 7. The centre
comes first, then the neighbour with lower atom tag, then the other neighbour.
Give both neighbour orders identical data for a tag-independent potential.
Use a covering neighbour list and distinct positions. The tables require
`threebody=True` (the default) and work with both `Evaluate` and `md.MD`.

### Building a diamond-cubic frame

The eight-atom conventional cell, which you will need for silicon and for any other
diamond-structure material:

```cpp
const double a0 = 5.431;  // (Å)
const double basis[8][3] = {
    {0.00, 0.00, 0.00}, {0.25, 0.25, 0.25},
    {0.50, 0.50, 0.00}, {0.75, 0.75, 0.25},
    {0.50, 0.00, 0.50}, {0.75, 0.25, 0.75},
    {0.00, 0.50, 0.50}, {0.25, 0.75, 0.75},
};

cpu::Frame frame(8 * nc * nc * nc);
auto x = frame.span(kAtom_x);
auto y = frame.span(kAtom_y);
auto z = frame.span(kAtom_z);
auto mass = frame.span(kAtom_mass);
auto Z    = frame.span(kAtom_atomic_number);
int idx = 0;
for (int ix = 0; ix < nc; ++ix)
  for (int iy = 0; iy < nc; ++iy)
    for (int iz = 0; iz < nc; ++iz)
      for (int k = 0; k < 8; ++k) {
          x[idx] = (ix + basis[k][0]) * a0;
          y[idx] = (iy + basis[k][1]) * a0;
          z[idx] = (iz + basis[k][2]) * a0;
          mass[idx] = 28.0855;
          Z[idx]    = 14;   // Si
          ++idx;
      }
frame.box = cpu::Box::cubic(a0 * nc);
```

Two atoms per lattice point, offset by ¼ along the body diagonal: that is what makes
the structure tetrahedral rather than close-packed.

### Results — silicon

From the same [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/manybody-potentials/REFERENCE.md):

| Quantity | Atomiverse | Reference | Error |
|---|---|---|---|
| Lattice constant $a_0$ | 5.4312 Å | 5.431 Å | **0.00 %** |
| Cohesive energy $E_{\text{coh}}$ | 4.3364 eV/atom | 4.3363 eV/atom | **0.00 %** |

Four to five significant figures — and it *should* be that good, precisely because SW
is strictly cutoff-terminated. There is no truncated tail to hide an error in, so the
agreement checks the transcribed parameters.

Reproducing fitted quantities is a necessary consistency check, not a proof
of the implementation. A complementary test compares structures that differ
in their local coordination:

| Structure (same number density) | $E$ (eV/atom) |
|---|---|
| **Diamond** (coordination 4) | **−4.3364** |
| fcc (coordination 12) | −3.4520 |

In this comparison, diamond is lower by about 0.88 eV per atom at
the stated equal density. The result is evidence for this parameterized
model under those conditions, not an impossibility result for all radial
pair potentials. Separately testing the angular energy and its derivatives
is still necessary: a wrong derivative can coexist with a correct energy
ordering. Phase stability at equal pressure also requires volume relaxation
and, at finite temperature, free-energy information.

## Reactive hydrocarbon bonds

In [second-generation REBO](https://doi.org/10.1088/0953-8984/14/4/312),
stretching a bond changes the strength of neighbouring bonds. The energy of
each unordered pair is

$$
E_{ij}=w_{ij}\left[(1+Q/r)A e^{-\alpha r}
-b_{ij}\sum_m B_m e^{-\beta_m r}\right],\qquad
b_{ij}=\tfrac12(p_{ij}+p_{ji})+\pi^{RC}+TD .
$$

The cosine taper $w$ drops from one to zero over 1.7–2.0 Å for C–C,
1.3–1.8 Å for C–H and 1.1–1.7 Å for H–H. For each direction, count
neighbours of each species with these weights, excluding the other end of
the bond. Write $N_{ij}=N_C+N_H$. Then

$$
p_{ij}^{-2}=1+P_{ij}(N_C,N_H)+
\sum_{k\ne j} w_{ik}G_i(\cos\theta_{jik},N_{ij})e^{\lambda_{ijk}} .
$$

Only hydrogen centres use a nonzero exponent,
$\lambda_{ijk}=4[(\rho_{kH}-r_{ik})-(\rho_{jH}-r_{ij})]$ in angstrom units.
Only carbon centres use $P$. The carbon angular fit blends two quintics
between coordinations 3.2 and 3.7.

Conjugation depends on the carbon neighbours of both endpoints. With $S$
a decreasing cosine taper between 2 and 3, define
$c_{ij}=\sum_{k\ne j,\;k\in C}w_{ik}S(N_{ki})$.
The radical and conjugation correction $\pi^{RC}$ and the C–C coefficient
$T$ use $(N_{ij},N_{ji},1+c_{ij}^2+c_{ji}^2)$, capped at $(4,4,9)$.
Tensor products of cubic Hermite segments reproduce the fitted knot values
and first partials. Mixed partials vanish at the knots. Between knots,
changing either endpoint coordination also changes the weight of the
slope at the other endpoint. Forces and virials include these terms when
several bonds are in their switching ranges. The local coordinates avoid
subtracting large powers of the absolute coordination.

For distinct $k,i,j,l$, $D$ sums $\sin^2\omega_{kijl}$ weighted by the
two outer bond switches (C–H ends at 1.6 Å here). Each bend also contributes
a cubic factor rising from zero to one as its cosine goes from −1 to −0.995.
The dihedral therefore affects bond order even without a separate torsion term.

The force pass refreshes the counts, differentiates both directions and
combines the spline derivatives as $\nabla\pi^{RC}+D\nabla T$ before
adding $T\nabla D$. An edge $\mathbf d$ contributes
$-\mathbf d\otimes\partial E/\partial\mathbf d$ to the extensive virial.
Using shifted image coordinates on each edge keeps this valid across a
periodic face. Conjugation reaches three bonds away, so the communication
range is 6 Å plus skin even though neighbour enumeration uses 2 Å plus
skin. At bounded coordination the work is linear in atom count. A bond
with endpoint degrees $d_i,d_j$ has up to $(d_i-1)(d_j-1)$ outer-leg
pairs for the dihedral.

See the [Python hydrocarbon example](../user-guide/python.md#reactive-hydrocarbon-bonds).

## Reactive bond orders

Use `atv.potentials.ReaxFFBonds` to inspect how coordination changes the
strength of a bond. The energy includes dissociation and terminal triple-bond
stabilization. A complete reactive force field would also need the remaining
many-body terms, nonbonded interactions and a charge model. A trajectory
with this term alone therefore has limited physical meaning.

This example uses the CHO parameters from [Chenoweth, van Duin and Goddard
(2008)](https://doi.org/10.1021/jp709896w). Run it from the repository root.

```python
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(28)
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("atomic_number", np.array([6, 8], dtype=np.uint64))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("x", np.array([27.7, 0.81]))
atoms.insert("y", np.array([5.1, 5.22]))
atoms.insert("z", np.array([8.2, 8.31]))
frame["atoms"] = atoms

text = Path("tests/data/reaxff_cho.txt").read_text()
term = atv.potentials.ReaxFFBonds(text, {1: "H", 6: "C", 8: "O"})
ev = atv.Evaluate(units="real")
ev.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.5))
ev.set_evaluator(term)
ev.run(frame)
print(term.bond_tags, term.bond_orders)  # [[1 2]], about 2.42055
print(frame.meta["energy_bond"], frame["atoms"]["fx"], frame.meta["stress"])
```

The C and O atoms bond across the periodic boundary. Each positive corrected
order has one row of endpoint tags, smaller tag first. Distinct periodic
images can repeat a tag pair. Both arrays are copies and the fixed topology
stays unchanged. The term adds to `energy` and `energy_bond` in kcal/mol
(`real`) or eV (`metal`). Forces use that energy per Å and `stress` is the
extensive virial in energy units, ordered xx, yy, zz, xy, xz, yz.

Use a single rank and a neighbor list covering 5 Å, also for local MD.
The reader expects real-unit text with a title, counted general parameters,
four-line atom records, two-line bond records and off-diagonal records.
If the title declares units, use `UNITS: real` even after `#` or `!` and
even for a `metal` run. Later sections are ignored. Supply distinct labels
for all atomic numbers and decaying order parameters for every selected pair.
For a frame of $N$ atoms the evaluator retains at most $32N$ half-list edges.
Denser graphs raise an error even after a larger frame.
See the [force-field roadmap](../roadmap/force-fields.md) for coverage.

### From distance to force

Following [van Duin et al. (2001)](https://doi.org/10.1021/jp004368u),
each active channel has radial factor $a_k=\exp[p_k(r/r_k)^{n_k}]$.
A nonpositive elemental π radius disables its channel. With order cutoff
$c$, keep edges with $b=(1+c)a_\sigma+a_\pi+a_{\pi\pi}-c\ge0$.
Let $U_i=\sum_{e\ni i} b_e$ and $d_i=U_i-V_i$ for valence $V_i$.
The overcoordination correction uses

$$
f_2=\sum_{k=i,j}e^{-p_1d_k},\quad
f_3=-\log[(e^{-p_2d_i}+e^{-p_2d_j})/2]/p_2,\quad
F=\frac12\sum_{k=i,j}\frac{V_k+f_2}{V_k+f_2+f_3}.
$$

For the 1–3 correction use
$G_k=[1+\exp(p_3(U_k-V'_k-p_4 b^2)+p_5)]^{-1}$,
with geometrically mixed parameters. For each endpoint $k$, the mass in
the parameter file selects $V'_k$. Use `Val(angle)` for masses below 21 u
and `Val(boc)` for masses of 21 u or more.
Disabled corrections equal one. Set $B=bFG_iG_j$,
$(P,Q)=(a_\pi,a_{\pi\pi})F^2G_iG_j$ and $S=B-P-Q$.
The dissociation energy is

$$
-D_\sigma S\exp[p_{be1}(1-S^{p_{be2}})]-D_\pi P-D_{\pi\pi} Q.
$$

For $B\ge1$ on terminal C–O candidates (file masses 12 and 15.999),
or all such pairs when the integer part of $g_{37}$ is 2, add the following
term with $T_i=\sum_{e\ni i}B_e$ and zero-based general parameters $g$.

$$
\frac{g_{10}e^{-g_7(B-2.5)^2}
(e^{-g_3(T_i-B)}+e^{-g_3(T_j-B)})}
{1+25e^{g_4(T_i-V_i+T_j-V_j)}}.
$$

The evaluator forms derivatives before zeroing individual corrected orders
below $10^{-10}$. In reverse, each edge receives both endpoint derivatives
of the energy with respect to $T$, then both derivatives with respect to $U$.
This exchange of sums keeps the work linear in the neighbor list and retained
edges. For displacement $\mathbf d$ the force is
$-(dE/dr)\mathbf d/r$ and the virial contribution is $\mathbf d\otimes\mathbf F$.

## UF3 cubic splines

[UF3](https://doi.org/10.1038/s41524-023-01092-7) adds one spline for
each directed pair and one tensor product for each unordered pair of
neighbours of a centre. Pass unified parameter text in metal units and
map each Frame atomic number to its file label. A single-span example
gives $V_2(r)=8(1-r/4)^3$ eV inside 4 Å. At 2 Å the dimer has 2 eV,
since each endpoint contributes once.

```python
import atomiverse as atv
import molpy
import numpy as np

text = """#UF3 POT UNITS: metal
2B Si Si 0 3 uk
4 8
0 0 0 0 4 4 4 4
4
8 0 0 0
#
"""
frame = molpy.Frame()
frame.box = molpy.Box.cube(12)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
for key, values in zip("xyz", ([4.0, 6.0], [4.0, 4.0], [4.0, 4.0])):
    atoms.insert(key, np.array(values))
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint64))
frame["atoms"] = atoms
term = atv.potentials.UF3(text, {14: "Si"}, threebody=False)
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term).run(frame)
print(frame.meta["energy"])
```

For a fitted model, replace `text` with the contents of the unified file
and omit `threebody=False`. Use the same evaluator and neighbour list with
`atv.md.MD` in metal units for local dynamics. Give each atom a mass and
three velocity components and set an integrator before running MD.

Each block starts with `#UF3 POT UNITS: metal` and ends with `#`.
Supply one `2B` block per unordered species pair and, by default, one
`3B` block per centre and unordered neighbour pair. The supported trims
are `0 3`. Use `uk` for uniform intervals or `nk` for nonuniform ones,
with four copies of each endpoint and strictly increasing interior knots.
A dimension with $N$ knots has $N-4$ coefficients. Pairs require positive
distances at or above the first knot and vanish at the upper cutoff.
Each pair range must cover the corresponding three-body legs.

For a centre $i$ with neighbours $j,k$, let $u=x_j-x_i$, $v=x_k-x_i$
use the listed periodic images. Set $a=|u|$, $b=|v|$ and $c=|v-u|$.
The three-body block lists cutoffs $(2R,R,R)$ and knot vectors in
$jk,ik,ij$ order. Coefficients run in the opposite order, with $jk$
varying fastest. Like neighbours need identical leg grids and symmetric
coefficients. Outside any of the three grids the term vanishes.
At the upper endpoint use the limit of the last cubic.

$$
V_3=\sum_{lmn} C_{lmn} B_l(a) B_m(b) B_n(c).
$$

Four basis functions per axis are active. Contract the 64 entries along
$c$, then $b$, then $a$, using the derivative of one basis at a time
for the three partial derivatives. With $P=V_{3,a}u/a$, $Q=V_{3,b}v/b$
and $S=V_{3,c}(v-u)/c$, the forces are $P+Q$, $S-P$ and $-Q-S$.
The extensive virial is $u\otimes F_j+v\otimes F_k$. Read it from
`frame.meta["stress"]` in $xx,yy,zz,xy,xz,yz$ order (eV).
Both body orders contribute to `energy_pair` and `energy`.

## Forces and neighbor data

### Two passes for EAM

You cannot compute an EAM force in one sweep. The force on $i$ is

$$
\mathbf{F}_i = -\sum_{j\ne i}\Bigl[\phi'(r_{ij}) + \bigl(F'(\rho_i) + F'(\rho_j)\bigr) f'(r_{ij})\Bigr]\hat{\mathbf{r}}_{ij},
$$

which needs $F'(\rho_j)$ — the embedding derivative **at the neighbour**. So $\rho$ must
be known everywhere before any force is evaluated:

1. **Pass 1** — for every atom, accumulate $\rho_i = \sum_j f(r_{ij})$, then $F'(\rho_i)$.
2. **Pass 2** — walk the pairs again and build the forces.

Both passes live inside one `launch()`. Note the structure of that force expression:
it is *not* pairwise, even though it is written as a sum over pairs, because the
coefficient of each pair term depends on the environments of both endpoints.

### The full neighbor list

The environment sum needs contributions from all neighbors. With a full
neighbor list, each atom's row can provide that sum directly. With a half
list, each stored pair must instead update the environments of both endpoints,
with the required communication in a distributed calculation. A half-list
algorithm is therefore possible; simply summing each incomplete row as if it
were complete is not correct.

An angular term also requires complete neighbor information around its
central atom so that neighbor pairs can be enumerated. This is a requirement
on the available information, not a universal requirement that every
many-body implementation use the same list representation.

You register one `NeighborList` in every case. Each evaluator declares through
`cpu::NeighborConsumer::neighbor_list_mode()` whether it reads half or full
rows, and the driver builds what the registered evaluators need. `cpu::EAM` uses a half
list: it adds the density to both endpoints of a pair, and in a parallel run sums the
ghost contributions back to the owners. `cpu::ADP`, `cpu::StillingerWeber` and `cpu::Tersoff`
use the full list.

A stable-looking trajectory does not rule out a missing environment
contribution. Compare both energies and forces at explicit test geometries.

### Force verification

Both potentials are checked against a central difference of the energy the component
actually reports:

$$
F_{i\alpha} \stackrel{?}{=} -\frac{E(x_{i\alpha}+h) - E(x_{i\alpha}-h)}{2h}
$$

to 10⁻⁶ eV/Å in
[`test_eam.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/potentials/test_eam.cpp).
[`test_sw.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/potentials/test_sw.cpp)
checks the radial derivatives to 10⁻⁵ relative and the component forces against them.
The EAM test also compares energy, forces and virial with LAMMPS.

An **energy-only** test cannot detect a force that is the
gradient of a *different* functional than the energy.

The counting rules are:

- A half list visits each **pair** once: add the pair energy once and write the force
  to both atoms.
- A full list visits each pair twice. Either take one of the two visits, or halve
  the pair energy and virial and write only atom $i$'s force on each visit. Do not
  halve an embedding energy counted once per central atom.
- A **triplet** is enumerated once per **vertex**, so the three-body term is not halved.

For a translation-invariant three-body term, differentiating the two leg
coordinates gives $\mathbf F_j$ and $\mathbf F_k$. The central force obeys
$\mathbf F_i=-(\mathbf F_j+\mathbf F_k)$. This relation can be used for
accumulation and checked independently against coordinate finite differences.

## Component responsibilities

`cpu::Pair` models one thing: `fpair(r²)`, a scalar force magnitude as a function of
a squared separation. It holds **no per-atom state** and knows nothing of triplets.
EAM needs the density at both atoms, and Stillinger–Weber needs pairs of neighbors, so
both derive from `cpu::Potential` and `cpu::NeighborConsumer` instead.
Both go through `set_evaluator`, or `.on(md::Phase::force).add(...)` with an explicit
order. `set_evaluator` accepts several evaluators; their energies and forces add up.

## What the model establishes

- A radial pair model has structural restrictions, but it is not universally
  incapable of stabilizing an open crystal. Assess its intended physical
  scope and the assumptions of any elasticity or defect argument.
- A nonlinear embedding function makes the energy depend on local
  environments. Both endpoints' environment derivatives contribute to the
  force associated with a pair separation.
- Angular terms provide an explicit way to favor tetrahedral geometry.
  A parameterization validated for silicon is not thereby validated for
  another tetrahedrally coordinated material.
- The algorithm must account for all required neighbor contributions and
  avoid double counting. Full- and half-list implementations may organize
  that work differently.
- Agreement with a fitted number, a plausible energy ordering, or a smooth
  trajectory is useful but incomplete evidence. Combine independent force,
  cutoff, size, structure, and defect checks appropriate to the question.

## References

- M. S. Daw and M. I. Baskes, "Embedded-atom method: Derivation and application to
  impurities, surfaces, and other defects in metals", *Phys. Rev. B* **29**, 6443 (1984).
- M. W. Finnis and J. E. Sinclair, "A simple empirical N-body potential for transition
  metals", *Philos. Mag. A* **50**, 45 (1984).
- A. P. Sutton and J. Chen, "Long-range Finnis-Sinclair potentials",
  *Philos. Mag. Lett.* **61**, 139 (1990).
- F. H. Stillinger and T. A. Weber, "Computer simulation of local order in condensed
  phases of silicon", *Phys. Rev. B* **31**, 5262 (1985).
- M. C. Rechtsman, F. H. Stillinger, and S. Torquato,
  ["Synthetic diamond and wurtzite structures self-assemble with isotropic pair interactions"](https://arxiv.org/abs/0709.3807),
  *Phys. Rev. E* **75**, 031403 (2007), DOI: 10.1103/PhysRevE.75.031403.
- C. Kittel, *Introduction to Solid State Physics*, 8th ed. — elastic constants
  (Table 3, Ch. 3) and cohesive energies (Ch. 3).

## Questions for reflection

Show how linear embedding reduces to pair interactions. What changes in the force on a pair when a third atom moves without changing that pair distance?
