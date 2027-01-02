# Methods

Which **preset** and **evaluator** to use for each job. For the underlying
vocabulary (Driver / Component / Frame / Criterion), start with
[Core concepts](concepts.md). Scientific theory and literature numbers live
in the [Tutorial](../tutorial/).

Every calculation is a **driver** (what kind of job) plus an **evaluator**
component (how energy and forces are computed). The two axes are independent:
any evaluator can be bound to any driver, which is how the same
`cpu::md::MD` loop runs both a Lennard-Jones fluid and ab-initio MD.

## Drivers — what kind of job

Each driver below is a **preset**: an ordinary loop whose constructor
pre-attaches the policy and infrastructure that kind of job wants. There is
no category hierarchy behind them — one loop-node class (`cpu::Driver<P>`)
serves them all, and *when the loop stops* is a policy object you can replace.

| Driver | Job type | Stops when |
|---|---|---|
| `cpu::Evaluate` | single point | after exactly one pass |
| `cpu::md::MD` | molecular dynamics | the step budget is exhausted |
| `cpu::minimizer::Minimize` | geometry optimization | the `ForceConverged` criterion says so |
| `cpu::vib::Hessian` | vibrational analysis | all 6N displacements are done |
| `cpu::mc::MC` | Monte Carlo sampling | the trial-move budget is exhausted |
| `cpu::PathDriver` | transition path (CI-NEB) | every replica of the band has converged |

`cuda::Evaluate`, `cuda::md::MD`, and `cuda::minimizer::Minimize` mirror the
first three on the GPU with the same API. `cuda::mc::MC`, `cuda::vib::Hessian`
and `cuda::PathDriver` cover the narrower cases listed in the
[roadmap](../roadmap/index.md).

Two policy slots let you change *when* a run ends without writing a driver:

- `driver.add_criterion(c)` — **plural**. A `cpu::Criterion` is a Component the
  driver polls once per
  iteration; it returns `Continue`, `Converged`, or `Stop`; several compose,
  most-severe-wins. In-tree: `ForceConverged`, `PressureConverged`,
  `StressConverged`, `AllReplicasConverged`, `StopOnNaN`. Writing your own (LAMMPS's `fix halt`: "stop above 2000 K") is
  about ten lines, from outside the library. Ask the driver for the outcome:
  `driver.converged()`, `driver.stop_reason()`.
- `driver.set_outcome(p)` — **singular**. A `cpu::OutcomePolicy` decides
  whether the iteration that just ran is kept (`Commit`) or undone
  (`Rollback`). `MC` attaches `cpu::Metropolis`; a GCMC or REMD acceptance
  rule goes here too.

## Energy / force sources — how the energy is computed

| Method | Component (kind) | Build flag |
|---|---|---|
| Lennard-Jones + bonded styles | `PairLJCut` / `BondHarmonic` / … (`Potential`) | `ATV_BUILD_POTENTIALS` |
| Reciprocal-space electrostatics | `KSpaceEwald` / `KSpacePME` / `KSpacePPPM` (`Potential`) | `ATV_BUILD_KSPACE` |
| Gaussian SCF — Hartree-Fock and Kohn-Sham | `cpu::scf::RHF` / `UHF` / `ROHF` / `GHF` / `RKS` / `UKS` / `ROKS` (`HF`) | `ATV_BUILD_HF` |
| Plane-wave DFT | `cpu::pw::PW` (nested `Driver<pw::Phase>`) | `ATV_BUILD_PW` |
| Gaussian-and-plane-waves DFT | `cpu::gpw::GpwDft` (nested `Driver<gpw::Phase>`) | `ATV_BUILD_GPW` |
| NDDO semiempirics | `cpu::semiempirical::AM1` / `RM1` / `MNDO` / `PM3` (nested `Driver<nddo::Phase>`) | `ATV_BUILD_SEMIEMPIRICAL` |
| DFTB | `cpu::semiempirical::DFTB0` / `DFTB3` (`Semiempirical`); `DFTB2` is also a nested `Driver<scc::Phase>` | `ATV_BUILD_SEMIEMPIRICAL` |
| Extended tight binding | `cpu::semiempirical::GFN0` / `GFN1` / `GFN2` / `IPEA` (`Semiempirical`) | `ATV_BUILD_SEMIEMPIRICAL` |

Most methods are a **concrete type** carrying its parameters as constructor
arguments and checked `set_*` calls, with `calc_energy(frame)` as the entry point —
`cpu::scf::RHF`/`UHF`/`RKS`/`UKS` (`cpu/scf/methods.h`), `cpu::pw::PW`
(`cpu/planewave/pw.h`), `cpu::gpw::GpwDft` (`cpu/gpw/gpw.h`),
`cpu::semiempirical::AM1`/`RM1` (`cpu/semiempirical/am1.h`). `PW` and
`GpwDft` want one `build(reference)` before the first `calc_energy()`; Gaussian SCF
and AM1/RM1 build themselves on first use. AM1/RM1 also permit explicit
`build(reference)` to prepare their workspace.

`GpwDft` takes one `Kind` (element + contracted Gaussian basis + GTH
pseudopotential) per element and reads positions [Å], Z (`kAtom_atomic_number`) and the
orthorhombic box from the Frame; `calc_energy(frame)` writes the energy [eV] and
`calc_forces(frame)` also writes `kAtom_f*` [eV/Å]. For Born–Oppenheimer work,
mount the method directly on the outer Driver:

```cpp
using namespace ATV;
using molrs::Element;

cpu::gpw::Kind O{Element::O, cpu::gpw::GaussianBasis{Element::O, "DZVP-MOLOPT-GTH"},
                 cpu::gpw::GthPotential{Element::O, "GTH-PBE-q6"}};
cpu::gpw::Kind H{Element::H, cpu::gpw::GaussianBasis{Element::H, "DZVP-MOLOPT-GTH"},
                 cpu::gpw::GthPotential{Element::H, "GTH-PBE-q1"}};
cpu::gpw::GpwDft dft{{O, H}, 400.0, cpu::xc::XCType::PBE};  // density cutoff (Ry)

cpu::Evaluate driver;
driver.set_units("metal");
driver.on(evaluate::Phase::evaluate).add_ref(dft);
driver.run(frame);
```

The parent phase requests energy/forces; stress is assembled when the plan
consumes it. The borrowed method must outlive the Driver.
`cpu::gpw::GPWEvaluator` wraps the method for the electronic propagators (CPMD,
second-gen CP, XL-BOMD).

## Classical molecular dynamics

Pair and bonded styles, neighbor lists, NVE/NVT/NPT, and reciprocal-space
electrostatics (Ewald / PME under `ATV_BUILD_KSPACE`). Components are attached
with LAMMPS-shaped categorical setters.

```cpp
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
using namespace ATV;

cpu::md::MD sim;
sim.set_units("metal");                                  // eV, Å, ps, K
sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});     // eps (eV), sigma (Å), rcut (Å)
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});     // cutoff (Å), skin (Å)
sim.set_integrator(cpu::md::VelocityVerlet{0.001});      // dt (ps)
sim.set_thermostat(cpu::md::NoseHoover{300.0, 0.1, 0.001});  // T (K), tau_T (ps), dt (ps)
sim.set_thermo(100);
sim.build();
sim.run(frame, 1000);
```

The thermostat takes the timestep too — it integrates its own chain variable on
the same clock as the integrator, so pass the same `dt`.

See [Chapter 10](../tutorial/ch10-classical-md.md) and
[Chapter 11](../tutorial/ch11-ensembles.md).

### Periodic cosine angles

Use `atv.potentials.angle.CosinePeriodic(C, B, n)` to give a bend multiple
preferred angles. For each raw `angles.type_id`, supply a finite scale $C$
in run energy units, a sign $B$ of $+1$ or $-1$, and a positive integer
multiplicity $n$. Give all three tables the same nonzero length, including
valid entries for unused indices. The energy is

$$
E = \frac{2C}{n^2}\left[1-B(-1)^n\cos(n\theta)\right].
$$

At a straight angle, $B=+1$ gives zero energy and $B=-1$ gives $4C/n^2$.
The middle atom is the vertex. Both minimum-image legs must have nonzero
length. With $c=\cos\theta$, one Chebyshev recurrence of $n-1$ steps gives
$T_n=cU_{n-1}-U_{n-2}$ and $T'_n=nU_{n-1}$. This evaluates the energy and
its derivative in $c$ without dividing by $\sin\theta$, even at linear angles.

Here the first leg wraps across the box and the angle is $90^\circ$.
With $n=3$ the cosine term vanishes, giving $E=10/9$.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([9.25, 0.25, 0.25]))
atoms.insert("y", np.array([9.75, 9.75, 1.25]))
atoms.insert("z", np.full(3, 0.5))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for field, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
    angles.insert(field, np.array([value], dtype=np.uint64))
frame["angles"] = angles

bend = atv.potentials.angle.CosinePeriodic(C=[5.0], B=[1], n=[3])
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(bend)
driver.run(frame)
print(frame.meta["energy_angle"])  # 1.1111111111111112
```

For dynamics, register the bend with `atv.md.MD.set_evaluator` and choose
an integrator. See the [bonded roadmap](../roadmap/force-fields.md#1-bonded)
for backend support.

### Displaced cosine angles

Use `atv.potentials.angle.CosineShift(scale, theta0, convention="shift")` for
a bend centered at $\theta_0$. Give one finite scale in run energy units
and one reference angle in radians for every raw `angles.type_id`. The two
tables must have the same nonzero length. For types 1 and 3, include unused
entries at 0 and 2. The middle atom is the vertex. Each minimum-image leg
must have nonzero length.

| Convention | Scale | Energy away from collinearity | Energy at an interior minimum |
| --- | --- | --- | --- |
| `shift` | Well depth $U$ | $-U[1+\cos(\theta-\theta_0)]/2$ | $-U$ |
| `delta` | Amplitude $K$ | $K[1-\cos(\theta-\theta_0)]$ | $0$ |

For $U=2K$ the forces agree. When $\sin\theta\ge 0.001$, the delta energy
exceeds the shift energy by $U$. Near a straight or folded angle, both
conventions use $h=\max(\sin\theta,0.001)$ in the force denominator.
Shift also replaces $\sin\theta$ by $h$ in the energy term
$-U\sin\theta\sin\theta_0/2$. Delta keeps the true sine in its energy.
Below the floor, the regularized forces need not equal the energy gradient.

Use `atv.potentials.angle.CosineShiftExp(Umin, theta0, a)` to change the
stiffness at fixed well depth. Supply three finite, nonempty tables of
the same length, indexed by raw angle type as above. Give $U_{\min}$ in
run energy units, $\theta_0$ in radians and signed, dimensionless $a$.
With $c=\cos\theta$ and $p=c\cos\theta_0+h\sin\theta_0$, the energy is

$$
E = \begin{cases}
-U_{\min}(1+p)[4+a(p-1)]/8 & |a|<0.001,\\
-U_{\min}\dfrac{\exp[a(1+p)/2]-1}{\exp(a)-1} & |a|\ge 0.001.
\end{cases}
$$

At $a=0$ this gives the shift convention. Positive $a$ narrows the well
and negative $a$ broadens it. The same sine floor $h$ applies to the
energy and the angular force projection. Below the floor the regularized
force need not equal the energy gradient. A collapsed leg raises an error.

The first leg in this example crosses the periodic boundary. The angle is
$90^\circ$, so each evaluation gives the energy at the minimum.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([9.25, 0.25, 0.25]))
atoms.insert("y", np.array([9.75, 9.75, 1.25]))
atoms.insert("z", np.full(3, 0.5))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for field, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
    angles.insert(field, np.array([value], dtype=np.uint64))
frame["angles"] = angles

for mode, scale in (("shift", 5.0), ("delta", 2.5)):
    term = atv.potentials.angle.CosineShift([scale], [np.pi / 2], convention=mode)
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(term)
    driver.run(frame)
    print(mode, frame.meta["energy_angle"])  # -5 and 0 to roundoff

term = atv.potentials.angle.CosineShiftExp(Umin=[5.0], theta0=[np.pi / 2], a=[8.0])
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_angle"])  # -5 to roundoff
```

For dynamics, pass the same term to `atv.md.MD.set_evaluator` and set a
time integrator. See the [bonded roadmap](../roadmap/force-fields.md#1-bonded)
for backend support.

### Coupled stretches and bends

Use `atv.potentials.angle.Cross(Kss, Kbs0, Kbs1, r00, r01, theta0)` when
stretching one leg changes the force along the other or the bending torque.
For an ordered angle $i,j,k$, let $r$ and $s$ be the minimum-image lengths
of $i-j$ and $k-j$, and let $\theta$ be the angle at $j$. With
$p=r-r_{00}$, $q=s-r_{01}$ and $d=\theta-\theta_0$, the contribution is

$$
E=K_{ss}pq+(K_{bs0}p+K_{bs1}q)d.
$$

Supply six nonempty, finite tables of equal length indexed by raw
`angles.type_id`, starting at zero. The signed couplings have units of
energy/length² for `Kss` and energy/(length rad) for `Kbs0` and `Kbs1`.
Use run lengths for `r00` and `r01` and radians for `theta0`. Reversing
the endpoints requires swapping both reference lengths and both stretch–bend
couplings to preserve the interaction. There is no separate endpoint spring.

Both legs must be nonzero. The angular force divides by
$\max(\sin\theta,0.001)$, so near collinearity the force can differ from
the exact gradient. The energy and radial derivatives use the true angle.
Exactly straight legs still transmit radial forces.

Evaluate the coupling on a wrapped right angle with leg lengths 1 and 1.5.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([9.25, 0.25, 0.25]))
atoms.insert("y", np.array([9.75, 9.75, 1.25]))
atoms.insert("z", np.full(3, 0.5))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
    angles.insert(key, np.array([value], dtype=np.uint64))
frame["angles"] = angles

term = atv.potentials.angle.Cross([3.25], [-1.75], [2.625], [1.05], [1.37], [np.deg2rad(107)])
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_angle"])  # approximately -0.148338
```

The same term works with `atv.md.MD.set_evaluator`. See the
[bonded roadmap](../roadmap/force-fields.md#1-bonded) for backend support.

### Cosine angles with damped Buckingham endpoints

For a MOF-FF angle, `CosineBuck6D` adds $K[1+\cos(n\theta-\phi)]$ to
`energy_angle` and a damped Buckingham term to `energy_pair`. Each listed
angle contributes once, even when two angles share their endpoints.
Use the two nonzero minimum-image legs from the central atom to locate
the endpoints. Their separation $r$ in that image determines the interaction

$$
U(r)=A e^{-\kappa r} - \frac{C r^8}{r^{14}+D},\qquad 0<r<r_c.
$$

Index $K$, positive integer $n$ and phase $\phi$ (radians) by angle type.
Provide every unordered pair of atom types from zero, including diagonals.
Each row gives $A,\kappa,C,D,r_c$ in run units of energy, inverse length,
energy times length⁶, length¹⁴ and length. Use positive $\kappa,r_c$ and
nonnegative $D$. Register a neighbor list covering the largest cutoff.
Each replica needs a complete Frame. Run `CosineBuck6D` on a single rank
or use serial execution per replica with spatial decomposition disabled.
When adding ordinary dispersion, supply the bonds and set its 1–3 weight
to zero to avoid double counting. The angle adds no charge term.

Reuse the periodic three-atom Frame from the preceding example.

```python
term = atv.potentials.angle.CosineBuck6D([2.75], [3], [np.deg2rad(37)], {(0, 0): (1030, 3.061, 457.179, 4.521, 3.2)})
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_angle"], frame.meta["energy_pair"])
```

At the default `smooth=1`, `energy_shift=True` subtracts $U(r_c)$ inside
the cutoff. For $0\le\mathrm{smooth}<1$, switching replaces the shift.
Between $r_s=\mathrm{smooth}\,r_c$ and $r_c$, set $x=(r-r_s)/(r_c-r_s)$
and $S=1-10x^3+15x^4-6x^5$. The angle convention uses energy $US$ and
scaled radial force $-rU'S+US'$ with derivatives taken in $r$.
This force is nonconservative. The bend also floors only the force
denominator at $\sin\theta=0.001$. For energy conservation studies,
disable switching and keep angles away from collinearity.

## Gaussian-basis SCF

Hartree-Fock and Kohn-Sham DFT for molecules, with analytic gradients. Basis
sets include `STO3G`, `Pople631G`, `Pople631Gs`, `Def2SVP` and `Def2TZVP`;
functionals include `LSDA`, `PBE`, `B3LYP` and `PBE0`. The `BasisSet` and
`XCType` enumerations list them all.

Construct a **concrete method** with its parameters as constructor arguments and
pass a `Frame`:

```cpp
#include "atomiverse/cpu/scf/methods.h"
using namespace ATV;

cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10,
                  /*max_iter=*/100};
const auto result = rhf.calc_energy(frame);  // also on the object and on the Frame
double e_ha = result.energy_ha;              // total energy [Hartree]
double e_ev = frame.meta.get(ATV::kEnergy);  // the same energy [eV]
bool ok = result.converged;

// forces:
// cpu::scf::GradientResult g = rhf.calc_forces(frame);  // eV/Å, also written to
//                                                  // the fx/fy/fz columns
```

`calc_energy()` writes eV to `frame.meta[kEnergy]`; the Hartree internals stay on the
method (`energy()`, `converged()`, `iterations()`, `determinant()`).

Open-shell and KS:

```cpp
#include "atomiverse/cpu/scf/methods.h"
using namespace ATV;

cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/4, /*charge=*/1};
uhf.calc_energy(frame);

cpu::scf::RKS rks{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE};
rks.calc_energy(frame);

cpu::scf::UKS uks{cpu::scf::BasisSet::STO3G, /*n_alpha=*/1, /*n_beta=*/1, cpu::xc::XCType::LSDA};
uks.calc_energy(frame);
```

Chapters [2](../tutorial/ch02-rhf.md)–[7](../tutorial/ch07-correlation.md)
cover this arc, from a bare fixed-point loop to hybrid functionals.

### Molecular geometrical counterpoise

Use `atv.scf.GCP` to compute the [geometrical counterpoise correction](https://doi.org/10.1063/1.3700154)
for basis set superposition error. Select `GCP.Method.HF3c` for the undamped
[HF/MINIX fit](https://doi.org/10.1002/jcc.23317) or `GCP.Method.PBEh3c` for
the damped [modified def2-mSVP fit](https://doi.org/10.1063/1.4927476).
The example evaluates the correction on two carbon atoms 3 Bohr apart.

```python
import atomiverse as atv
import molpy
import numpy as np

atoms = {
    "atomic_number": np.array([6, 6], dtype=np.uint32),
    "x": np.array([0.0, 3.0]),
    "y": np.zeros(2),
    "z": np.zeros(2),
}
frame = molpy.Frame({"atoms": atoms}, meta={"units_style": "electron"}, box=molpy.Box.cube(150))
term = atv.scf.GCP(atv.scf.GCP.Method.PBEh3c)
driver = atv.Evaluate(units="electron")
driver.set_neighbor(atv.neighbor.NeighborList(60.0, 0.3))
driver.set_evaluator(term).run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

The energy and Cartesian forces use the run's physical units (Hartree and
Hartree/Bohr here). The neighbor cutoff must cover 60 Bohr in run units
with positive skin or extra reach. For `metal`, for example, use a 32 Å
cutoff and 0.3 Å skin. Only the original molecular separations count,
even across a cell face. No lattice sum or stress is evaluated.

Supply real nuclei with distinct positions. The fit tabulates H through Kr.
For heavier elements it uses lower homologues, subtracting 18 from Z for
Rb–Xe, 36 for Cs–La and 50 for Hf–Rn. Ce–Lu and Th–Pu use Sc.
Fr–Ac and elements above Pu have no valid table index.

Mount the term once alongside an electronic evaluator to add its energy
and forces. It needs no SCF solution or ghost basis functions and excludes
dispersion and the HF-3c short-range correction. It covers both intra-
and intermolecular pairs. For an interaction correction, subtract the
two isolated fragment energies from the combined energy at fixed geometry.

### HF-3c molecular energies

[Sure and Grimme's HF-3c](https://doi.org/10.1002/jcc.23317) adds three
geometry terms to exact Hartree–Fock in the spherical MINIX basis. The
following example evaluates an isolated water molecule.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.757, -0.757]))
atoms.insert("y", np.zeros(3))
atoms.insert("z", np.array([0.0, 0.586, 0.586]))
frame["atoms"] = atoms
result = atv.scf.HF3c(tol=1e-10).calc_energy(frame)
print(result.e_hf, result.e_d3, result.e_gcp, result.e_srb, result.e_tot)
print(result.iterations, frame.meta["energy"])
```

The five result energies are in Hartree. On success, `calc_energy` writes the
same total to `frame.meta["energy"]` and `frame.meta["energy_electronic"]`
in Frame units (eV for `electronic`). The reference includes nuclear
repulsion. The corrections are pairwise
D3 with Becke–Johnson damping, geometric counterpoise (gCP) and the short-range
basis correction (SRB). Compare a combined gCP/SRB value with
`result.e_gcp + result.e_srb`. For frozen binding, subtract the two isolated
fragment energies from the dimer energy, keeping the fragment coordinates
fixed and using each fragment's own basis.

The dispersion and counterpoise terms retain the original fit’s rounded
element tables and coordinate conversion of 0.52917726 Å per Bohr. The
short-range pair radii use 0.5291772083 Å per Bohr. These conventions
can affect the last digits compared with standalone corrections.

For comparisons with archived gCP output, use the coordinates that the
XYZ reader actually read. The legacy reader truncates each coordinate
toward zero after ten decimal places in Å. For example, in the centered
S22-16 acetylene fragment this shortens the C–C distance from 1.207263 Å
to 1.2072629999 Å and changes the last printed digit of gCP + SRB.
`HF3c` uses the coordinates supplied in the Frame without this truncation.

HF-3c uses fixed distance cutoffs of 40 Bohr for D3 coordination numbers,
60 Bohr for gCP and SRB, and $\sqrt{9000}$ Bohr (about 94.87 Bohr) for
D3 pair energies. If every distance between atoms on different fragments
exceeds the last cutoff, the interfragment dispersion is exactly zero.
The cutoffs do not truncate the HF/MINIX energy.

Use `charge` in elementary charges. The default reference is restricted.
For an unrestricted doublet water cation use
`atv.scf.HF3c(charge=1, occupations=(5, 4))`, where the counts are alpha
and beta electrons. The method covers H through Xe, uses def2 effective
cores for Rb through Xe and the lighter homologues for their gCP parameters.
Only H through Ar contribute to SRB. The basis is also available separately
as `atv.scf.RHF("MINIX")`.

HF-3c evaluates energies only, with no periodic images, ghost centers,
density fitting or adjustable corrections. A failed SCF raises an exception
and leaves both Frame energies unchanged. Set `tol` in Hartree and `max_iter`
to control convergence.

## Ab-initio MD

The same `MD` driver, with the SCF evaluator bound at the force phase. This is
the whole point of the architecture: nothing about the loop changes.

```cpp
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/scf/methods.h"
using namespace ATV;

cpu::md::MD aimd;
aimd.set_units("metal");
aimd.set_integrator(cpu::md::VelocityVerlet{0.0005});  // dt (ps)
aimd.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});  // concrete method as force component
aimd.build();
aimd.run(frame, 100);
```

## Plane-wave and GPW DFT

Plane-wave Kohn-Sham DFT (`cpu::pw`) targets periodic crystals: norm-conserving
pseudopotentials (analytic GTH in-tree, or a UPF file), a plane-wave cutoff, a
k-mesh, per-k Davidson diagonalization, and Pulay mixing. GPW (`cpu::gpw`) is
the CP2K-style hybrid — Gaussian orbitals with a plane-wave density — carrying
in-tree GTH pseudopotentials, MOLOPT basis sets, and DFT-D3 dispersion, so it
needs no external data files.

A plane-wave run takes a list of
`shared_ptr<const electronic::NormConservingPotential>`, one per species. Use
`GthPseudopotential(element, name)`, `UpfPseudopotential(path)`, or derive the public physical interface in an independent project. The built-ins and
custom providers use the same CPU NC operators; every Frame atom must match
the provider's explicit element. See the [independent extension](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md).

```cpp
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/planewave/pw.h"
using namespace ATV;

// in-tree analytic GTH (Si, 4 valence e⁻), wavefunction cutoff [Ry]
cpu::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4")}, 30.0};
pw.set_k_points({{4, 4, 4}, /*gamma_centered=*/true});
cpu::single_point(frame, pw);             // frame.meta.get(ATV::kEnergy) (eV)
```

See [Chapter 8](../tutorial/ch08-plane-wave.md) and
[Chapter 9](../tutorial/ch09-gpw.md).

## Geometry optimization

L-BFGS or conjugate gradient (Polak-Ribière+), hot-swappable on the same driver,
over *any* force provider — classical or quantum.

```cpp
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/scf/methods.h"
using namespace ATV;

cpu::minimizer::Minimize opt;
opt.set_units("metal");
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});  // memory, alpha0, max_ls
// Convergence is the criterion's, not the optimizer's. Omit it and Minimize
// attaches cpu::ForceConverged{} with its defaults.
opt.add_criterion(cpu::ForceConverged{/*ftol=*/0.05});  // eV/Å
opt.on(minimizer::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
opt.build();
opt.run(frame, 100);
```

### Minimizing in molecular coordinates

For a metal-unit Frame with type-0 bonds, this example relaxes lengths
toward 1 Å. Each bond contributes 0.5 eV/Å² times the squared extension.

```cpp
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"

ATV::BigInt relax_bonds(ATV::cpu::Frame& frame) {
    ATV::cuda::minimizer::InternalCoordinates method{0.8, 0.2};
    ATV::cuda::minimizer::Minimize opt;
    opt.set_units("metal");
    opt.set_optimizer_ref(method);
    opt.set_evaluator(ATV::cuda::BondHarmonic{{0.5}, {1.0}});
    opt.add_criterion(ATV::cuda::ForceConverged{1e-6});
    opt.build();
    return opt.run(frame, 100);
}
```

The arguments set initial inverse curvature and a step cap. The cap
applies to lengths in run units and to angular increments in radians.
Frame bonds, angles and signed proper torsions define the coordinates.
Add evaluators for the physical energy terms you need. Use a fixed cell
on one device with stable local atom rows and nonsingular geometry.
For the CUDA example, use a device that supports cooperative launches
when a fragment has more than 32 Cartesian components or internal
coordinates. The solver distributes that fragment across resident blocks.
Set the integer column `atoms.fixed` to 1 for anchors and 0 elsewhere.
Anchors retain their reactions and contribute to the virial. Only mobile
atoms enter the Cartesian convergence test.

Each fragment takes a Wilson step plus Cartesian descent in directions
missing from the topology. All fragments share one backtracking decision.
After 24 unsuccessful trials the optimizer restores the previous state and
reports `internal_line_search_failed` through `opt.stop_reason()`. Check
`opt.converged()` for success. After the run, `method.inner_iterations()`
gives the total LSQR iterations across fragments and trials.

### Stopping a CUDA minimization

Register criteria before calling `build()`. For example, given a metal-unit
Frame with Lennard-Jones atoms and a box wider than twice the cutoff,

```cpp
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

ATV::BigInt relax(ATV::cpu::Frame& frame) {
    ATV::cuda::minimizer::Minimize opt;
    opt.set_units("metal");
    opt.set_neighbor(ATV::cuda::NeighborList{8.5});
    opt.set_evaluator(ATV::cuda::PairLJCut{0.0103, 3.4, 8.5});
    ATV::cuda::minimizer::LBFGS method;
    opt.set_optimizer_ref(method);
    opt.add_criterion(ATV::cuda::ForceConverged{0.01});
    opt.add_criterion(ATV::cuda::StopOnNaN{});
    opt.build();
    return opt.run(frame, 400);
}
```

With FIRE, CG, steepest descent, internal coordinates or L-BFGS and
predicate-aware forces (`BondHarmonic`, `AngleHarmonic`, `DihedralFourier`
or `PairLJCut`), the driver submits moves in chunks that grow from one to 32
and keeps at most two chunks in flight. The device decides after every
move. Once a completed chunk reports a stop, the driver submits no more
chunks. For example, convergence at move 35 returns 35 even with a budget
of `BigInt{1} << 40`, with at most 95 moves submitted. CG, steepest descent
and L-BFGS stream trace records through fixed-size buffers. Host trace
storage grows with completed moves. FIRE and internal coordinates keep only
the latest metrics.
The first terminal vote freezes the state. Only completed moves count toward
the return value, trace and output cadence. A zero budget evaluates the
initial forces without polling criteria. CG and L-BFGS search along their
direction in a loop that the device controls: it evaluates as many trials as the
search needs and keeps the forces of the accepted one for the next move.

A custom CUDA criterion can override `device_policy()` to bind a callback
once per run. Enqueue a kernel on the supplied stream that reads the metrics
and writes one vote only when the enable flag is set. The first move has
index zero. All requirements must converge and the first stop takes priority.
Keep `verdict()` equivalent. A host-only criterion or a component without
predicate support selects the synchronous slow path for the whole run.

See [Chapter 12](../tutorial/ch12-geometry-optimization.md).

## Monte Carlo

For NVT Metropolis sampling, choose a mover to propose trial configurations
and an evaluator to score them. The trial budget counts both accepted and
rejected moves.

```cpp
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/translate_move.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
using namespace ATV;

const double eps = 0.0104, sigma = 3.4, cutoff = 6.8, skin = 0.3;  // eV, Å
cpu::mc::MC mc{/*T (K)=*/300.0, /*seed=*/12345u};
mc.set_units("metal");
mc.set_evaluator(cpu::PairLJCut{eps, sigma, cutoff});
mc.set_neighbor(cpu::NeighborList<>{cutoff, skin, 1, 0, true});
mc.set_mover(cpu::mc::TranslateMove{/*delta (Å)=*/0.2});
mc.build();
mc.run(frame, 100000);                    // 100k trial moves
double e = mc.current_energy();            // (eV); mc.acceptance_ratio() in [0,1]
```

### Single-device translations

This CUDA C++ example starts two atoms in a periodic box in reduced LJ
units. Compile it as a `.cu` file with C++20 and link against `atomiverse`
with CUDA and MC enabled. The neighbor cutoff must cover the pair cutoff
before adding the skin.

```cpp
#include <cstdio>
#include "atomiverse/cuda/montecarlo/mc.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12.0);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1.0;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_x)[i] = 1.25 - i;
        frame.span(kAtom_y)[i] = 4.0 + 0.5 * i;
        frame.span(kAtom_z)[i] = 4.0 + 0.25 * i;
    }

    ATV::cuda::mc::MC chain(0.5, 17);
    chain.set_units("lj");
    chain.set_mover(ATV::cuda::mc::TranslateMove{0.1});
    chain.set_neighbor(ATV::cuda::NeighborList{3.0, 0.3});
    chain.set_evaluator(ATV::cuda::PairLJCut{1.0, 1.0, 3.0});
    chain.build();
    chain.run(frame, 1000);
    std::printf("acceptance=%g energy=%g\n", chain.acceptance_ratio(),
                chain.current_energy());
}
```

Use one translation mover and one shifted LJ evaluator on a local Frame
without ghost atoms. Each attempt displaces one atom by up to 0.1 along
each axis. A rejection restores the previous coordinates, periodic image,
energy, forces and virial. Calling `run` again continues the Philox stream
and accumulates the acceptance counts. Equal seeds give different native
CPU and CUDA streams. See the [sampling roadmap](../roadmap/sampling.md)
for coverage.

## Semiempirical and tight binding

These parameterized electronic models have distinct accuracy and coverage
limits. All three families have CPU implementations. CUDA has AM1, RM1, MNDO,
PM3, DFTB0, GFN0 and GFN1.

- **NDDO** — `AM1`, `RM1`, `MNDO` and `PM3`, with analytic nuclear forces from
  three-direction Cartesian derivatives of the pair integrals, contracted with
  the converged density. Convergence requires both the density and the energy
  tolerance. For [MNDO and PM3 ions](../tutorial/ch17-semiempirical-am1.md#mndo-and-pm3-ions),
  set the molecular charge in units of the elementary charge. For example,
  use `MNDO(charge=1)` for ammonium or `PM3(charge=-1)` for methanoate.
  Both require a closed-shell singlet. See the [backend limits](../roadmap/semiempirical.md).
- **DFTB** — `DFTB0` (non-SCC), `DFTB2` (SCC) and `DFTB3` (third order) on the
  shipped Slater-Koster tables for H/C/N/O. [Molecular DFTB0](../tutorial/methods/semiempirical-dftb0.md)
  accepts mio-1-1 (default) and 3ob-3-1 for closed-shell molecules and ions. For neutral cells with either table,
  [periodic DFTB0](../tutorial/methods/semiempirical-dftb0.md#periodic-cells-and-bands)
  requires a global gap above 1e-8 Hartree at 0 K. A positive
  [electronic temperature](../tutorial/methods/semiempirical-dftb0.md#fermi-filling-at-fixed-electron-count)
  in kelvin selects one chemical potential across the mesh. Energy, forces
  and stress then refer to the Mermin free energy.
  DFTB2 supports mio-1-1 and
  [3ob-3-1 for molecules and crystals](../tutorial/methods/semiempirical-dftb2.md#periodic-3ob).
  For [3ob molecular ions](../tutorial/methods/semiempirical-dftb2.md#ionic-3ob),
  use the cluster boundary and an integer `charge` that leaves an even electron
  count. Positive values remove electrons. At positive electronic temperature
  the forces follow the free energy. Periodic 3ob requires a neutral closed
  shell. At Γ or on a k mesh, set `electronic_temperature` in kelvin for
  [Fermi occupations](../tutorial/methods/semiempirical-dftb2.md#electronic-temperature),
  free energy, charges, analytic forces and cell stress. Use mio for open-shell
  lattices at 0 K. Additional capabilities include two-body D3 dispersion,
  DFTB+U (forces by finite differences and cell stress at Γ), and
  [TD-DFTB excitation energies and oscillator strengths](../tutorial/methods/semiempirical-td-dftb.md)
  through `DFTB2.td_casida(frame, n_states)`. For a closed-shell mio insulator,
  call `set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))` first to
  couple vertical transitions across the grid. Oscillator strengths and
  dipoles are available only at Γ.
  For [DFTB3](../tutorial/methods/semiempirical-dftb3.md),
  select `DftbSkSet.threeob` and supply `k3obHubbardDerivsHa` for neutral
  closed-shell energy, gross charges and nuclear forces. For an isolated
  molecule, call [`method.td_casida(frame, n_states)`](../tutorial/methods/semiempirical-td-dftb.md#third-order-singlets)
  for vertical singlets with the full charge Hessian. For triplets, supply
  `kDftbSpinConstantsPbeHa` with `method.set_spin` and pass
  `channel=atv.semiempirical.TdDftbChannel.triplet`. Cluster and periodic
  3ob calculations damp short-range H–X and H–H screening with exponent 4.0
  by default. Call `method.set_hydrogen_damping(3.5)` to change it or
  `method.set_hydrogen_damping(None)` to keep full third order without
  damping. Read `method.hydrogen_damping` to check the setting. The
  mixed-set MioSketch calculation accepts only `None`. For periodic 3ob at
  zero temperature, pass `atv.semiempirical.MonkhorstPack((3, 1, 1))` or
  an explicit `atv.semiempirical.KPointList` to `method.set_k_points`.
  The default samples Γ alone.
- **Extended tight binding** — `GFN0`, `GFN1`, `GFN2` and `IPEA`, each with
  analytic forces and an FD Hessian. GFN0 accepts isolated molecules containing H, B, C, N, O, F, Si, P, S, Cl,
  [Br and I](../tutorial/methods/semiempirical-gfn0-xtb.md#methyl-bromide-and-methyl-iodide).
  On CPU `Evaluate` and `Hessian`, call `driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))`
  for water in metal units. The list must cover the entire molecule and reach at least
  40 Bohr, with positive skin at equality.
  The [water example](../tutorial/methods/semiempirical-gfn0-xtb.md#energy-charges-and-forces-in-python)
  shows the mounted call. Standalone calculations and private QM models manage their own lists.
  See the [chlorofluoromethane cation](../tutorial/methods/semiempirical-gfn0-xtb.md#chlorofluoromethane-cation)
  and the [phosphine sulfide example](../tutorial/methods/semiempirical-gfn0-xtb.md#phosphine-sulfide).
  For a radical with one
  unpaired electron, use `GFN0{0, 2}` for a neutral doublet. See the
  [charged doublet example](../tutorial/methods/semiempirical-gfn0-xtb.md#integer-open-shells).
  IPEA accepts isolated H/B/C/N/O/F/Si/P/S/Cl/Br/I molecules. For the
  [methyl halide singlets](../tutorial/methods/semiempirical-ipea-xtb.md#vertical-gaps-of-methyl-halides),
  both ions are doublets at 300 K. The gaps use the parent geometry and the
  affinity retains its sign. Energy, charges, forces and SCC diagnostics
  describe the parent.
  For vertical gaps of a neutral doublet, use `atv.semiempirical.IPEA(multiplicity=2)`.
  Enable removal and addition independently with `set_compute_vip(True)` and
  `set_compute_vea(True)`. Both default to singlet ions. Pass
  `daughter_multiplicity=3` to either setter to select a triplet.
  See [IPEA spin and charge selection](../tutorial/methods/semiempirical-ipea-xtb.md#python-single-point).
  For an isolated closed-shell H/C/N/O
  molecule, `GFN1{0, 1, 10000}` sets a 10000 K electronic temperature.
  The default is 0 K. The device constructor uses the same arguments.
  For GFN1, `mix_beta` controls the net atomic charge update. Neutral
  redistribution between shells uses a fraction `1 - (1 - mix_beta)²`.
  The stopping test still uses the largest unmixed shell residual.
  Pair `cuda::semiempirical::GFN1` with `cuda::Evaluate` for a device-resident SCC loop.
  Read free energy from the Frame and internal energy from `last_internal_energy()`
  in the same units. For the [GFN1 orbital spectrum](../tutorial/methods/semiempirical-gfn1-xtb.md#open-shells),
  call `last_orbital_energies()` and `last_homo_lumo_gap()` after evaluation.
  Both use eV even when the Frame uses another energy unit.
  GFN2 also accepts fluorine, phosphorus and sulfur. For [boron and chlorine](../tutorial/methods/semiempirical-gfn2-xtb.md#boron-and-chlorine)
  or [bromine and iodine](../tutorial/methods/semiempirical-gfn2-xtb.md#bromine-and-iodine),
  use an isolated molecule without solvation and keep `spin_scale=0`.
  The same restrictions apply to [lithium and sodium](../tutorial/methods/semiempirical-gfn2-xtb.md#lithium-and-sodium).
  At 0 K the default is an isolated
  singlet with common spatial orbitals. For separate alpha and beta orbitals
  on a molecule, pass `spin_scale=1.0`. A lattice requires the default zero scale.
  Choose `atv.semiempirical.GFN2(multiplicity=2)` for a doublet or
  `multiplicity=3` for a triplet, as in the
  [methyl radical example](../tutorial/methods/semiempirical-gfn2-xtb.md#open-shell-molecules). See the [phosphine sulfide example](../tutorial/methods/semiempirical-gfn2-xtb.md#single-point-with-forces)
  for energy, charges and signed forces in input order. Standalone calls supply
  neighbors automatically. On a driver such as `Evaluate` or `Hessian`, call
  `driver.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))` for this molecule
  in Å. Choose a cutoff that covers every unwrapped pair at every geometry,
  including displaced geometries. The skin does not extend that cutoff.
  With zero skin, leave a margin above the longest distance.
  For isolated molecules, apply a
  [static electric field](../tutorial/methods/semiempirical-gfn2-xtb.md#static-electric-field)
  with `method.set_electric_field((0.001, 0.0, 0.0))` in atomic units.
  The origin is the input coordinate origin. Pass `(0, 0, 0)` to remove the field.
  For a neutral three-dimensional periodic cell, select
  `boundary=atv.semiempirical.DftbBoundary.lattice` and call
  `method.calc_stress(frame)`. See the [triclinic example](../tutorial/methods/semiempirical-gfn2-xtb.md#periodic-stress).

Mount an NDDO method directly in the parent phase; its SCF uses the parent's
Runtime. Standalone `calc_energy(Frame&)` overwrites energy and charges and
preserves forces; `calc_energy(const Frame&)` updates only the method result;
`calc_forces(Frame&)` also overwrites the forces. Mounted evaluation adds energy
and requested forces and writes charges. The CPU methods treat isolated
molecules without stress. Charged species are supported, and RM1's parameters
cover H/C/N/O/P/S. For an open shell, pass the multiplicity as the second
argument to `AM1`. Use the same method in `Evaluate`, `MD` or `Minimize`.
On CPU, call `set_neighbor` on the driver to
[cover the whole molecule](../tutorial/ch17-semiempirical-am1.md#molecular-neighbor-coverage).
After each accepted step the next SCF starts from both spin densities.

#### Reading the NDDO density matrix

For molecular AM1, RM1, MNDO and PM3, read the spin-summed density after
a local calculation. After `method.calc_forces(frame)`, use
`result = method.last_result()` instead of the first line below.

```python
result = method.calc_energy(frame)
density = result.density_matrix
print(density.trace())  # valence electrons, including the effect of charge
```

Both axes follow the atoms in the Frame. Each atom contributes its valence
s orbital followed by px, py and pz when present. For example, water in
O, H, H order has six rows starting with the four oxygen orbitals.
The matrix is symmetric. In this orthogonal basis each diagonal entry is
the population of one atomic orbital in electrons.

Unrestricted AM1 also gives `result.alpha_density_matrix` and
`result.beta_density_matrix`. Their sum is `density_matrix`. An empty spin
such as beta in a hydrogen doublet gives a full matrix of zeros. Unavailable
matrices, including the separate spins in a restricted calculation and
all matrices after a failed call, have shape `(0, 0)`. Each access returns
an independent, full NumPy array of type `float64`. Earlier snapshots
survive a failed call. See the [NDDO roadmap](../roadmap/semiempirical.md#1-nddo)
for availability.

C++ stores the lower triangle by row in `NDDOResult::packed_density`,
`packed_alpha_density` and `packed_beta_density`. For zero-based indices
`i >= j`, read element `i * (i + 1) / 2 + j`. Exchange the indices for the
upper triangle. An unavailable vector is empty.

#### Reading NDDO orbitals

For a closed shell, read `result = method.calc_energy(frame)`. The
`result.orbital_energies_ev` array lists every valence orbital from lowest to
highest energy, including empty levels. The matching `result.occupations`
entries are 2 or 0 electrons. The first zero marks the lowest unoccupied
orbital (LUMO). The preceding level is the highest occupied orbital (HOMO).
Their energy difference is `result.homo_lumo_gap_ev`.
Orbital energies and gaps stay in eV in every Frame unit style.
For example, with a neutral water Frame without a cell, use
`method = atv.semiempirical.AM1(device="cuda")` and then
`result = method.calc_energy(frame)`. After `method.calc_forces(frame)`,
read `method.last_result().homo_lumo_gap_ev`. The spectrum uses the same
accepted density even when the force calculation relaxes the orbitals.

Open-shell AM1 uses `alpha_` and `beta_` on all three names,
for example `result.alpha_homo_lumo_gap_ev`. Each spin level holds 1 or 0
electrons. Each gap uses only levels of that spin. A full or empty channel
has no frontier pair and its gap is NaN. Unused channels and results from
producers without orbital output, including launcher energy payloads, have
empty arrays and NaN gaps. See the [NDDO roadmap](../roadmap/semiempirical.md#1-nddo)
for availability.

In Python, `calc_forces(frame)` still returns the force array in Frame units.
Use `method.last_result()` for a snapshot after either call. Each orbital
array access returns an independent NumPy copy. If Frame import fails or
the solve fails to converge, `method.last_result().converged` is false.
Orbital arrays are empty, and the gaps and `heat_of_formation_kcal_mol`
are NaN. An unfinished SCF can still report its trial energy and iteration
count. Earlier Python snapshots remain valid. In C++, copy the borrowed
`NDDOResult` before calling the method again, rebuilding it or resetting
its history.

The method keeps the last accepted density as the next SCF guess if Frame
import fails or a rejected trial leaves the orbital layout unchanged.
Changing an atomic species or the number of atoms can trigger a rebuild
that clears the density history before the solver rejects the Frame.

The classes in `cuda::semiempirical` have the same standalone calls for neutral
closed-shell CHNO molecules in FP64, including heat of formation and analytic
forces. They reject stress, nonzero charge, other elements and periodic cells.
CUDA `AM1` also solves open shells standalone with at most 32 orbitals. In
Python, pass `device="cuda"` to the same constructors.

See [Chapter 17](../tutorial/ch17-semiempirical-am1.md) for usage and the
[method-by-method roadmap](../roadmap/semiempirical.md) for coverage and
variant limits.

### Vertical singlet absorption with sTDA-xTB

For an isolated neutral closed-shell molecule of H, C, N and O, prepare the
zero-temperature reference once. This water example uses Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.zeros(3),
            "y": np.array([0.0, 0.757, -0.757]),
            "z": np.array([0.0, 0.587, 0.587]),
        }
    }
)
frame.meta["units_style"] = "electronic"
spectrum = atv.semiempirical.StdaXtb(frame, energy_cutoff_ev=18.0)
print(spectrum.energy_cutoff_ev, spectrum.pt_threshold_ha)
sticks = spectrum.solve(3)
for energy, strength in zip(sticks.energy_ev, sticks.oscillator_strength):
    print(energy, strength)
```

Each stick has a positive excitation energy in eV and a dimensionless
oscillator strength, which can be zero. The cutoff controls both the
[configuration selection](../tutorial/electronic-excitations.md#stda-xtb-singlets)
and the highest root returned. Changing it can move the lower roots.
The optional `pt_threshold_ha` defaults to 0.0001 Ha. Both settings are
read-only. Construct a new solver to change either value.
An empty selection or a request for more roots than the window contains raises `ValueError`.
Use `pair_occ` and `pair_virt` as zero-based MO indices into the full
extended basis. The first `n_primary` pairs are primary. Each `gap_ev`
includes the virtual shift. Check `residual_ha` per root.

The solver leaves the Frame unchanged. Construct a new solver after moving
atoms. The calculation uses open molecular positions and provides sticks
without broadening, nuclear gradients or a total energy.

### AM1-BCC charges (GAFF / GAFF2)

`AM1BCCCharges` computes molecular AM1-BCC or ABCG2 partial charges.
The correction family is independent of the GAFF generation.

1. It runs AM1 at the molecular graph's geometry to get the Mulliken base charges.
2. It averages those charges over topologically equivalent atoms.
3. It adds the AM1-BCC (`"bcc"`) or ABCG2 (`"abcg2"`) bond charge increments.

The graph must carry the molecule's bonds
and coordinates; the net charge is the `AM1` constructor argument `charge`.

```cpp
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
using namespace ATV::cpu::semiempirical;

AM1 am1{/*charge=*/-1};  // net molecular charge (e)
auto charges = AM1BCCCharges{am1, "bcc"}.assign(molecule); // owned charges [e]
```

The geometry is used as given. By default antechamber first optimises the
structure with sqm. To get the same, run a `Minimize` over a mounted `AM1`
before calling `assign`. The charge model accepts a chemical molecular graph
and returns charges in atom order without modifying that graph. Python uses
`AM1BCCCharges(method=AM1(charge=-1), correction="bcc").assign(molecule)`,
where `molecule` is a molpy `Atomistic`.

## Vibrations

A finite-difference Hessian plus thermochemistry, driven by
`cpu::vib::Hessian` over any force provider. See
[Chapter 14](../tutorial/ch14-vibrations.md).

## Observables

Derived quantities are **Observer** components that any driver can carry: radial
distribution functions, virial stress, Mulliken populations, and electron
densities. Writing them out is a separate **Recorder** component (XYZ, cube,
thermo). See [Chapter 13](../tutorial/ch13-observables.md).

## Following an intrinsic reaction coordinate

`Irc` starts at a saddle point and follows the steepest descent of all atoms
in mass-weighted coordinates $q_i=\sqrt{m_i}\,x_i$ to both sides, with the
constrained steps of Gonzalez and Schlegel (J. Chem. Phys. 90, 2154, 1989).
The direction away from the saddle is the imaginary mode of a `Hessian`
run. This example inverts ammonia through its planar saddle.

```python
import molpy
import numpy as np
import atomiverse as atv
from atomiverse.path import Irc

angle = 2 * np.pi / 3 * np.arange(3)
columns = {
    "x": np.concatenate([[0.0], 0.98 * np.cos(angle)]),
    "y": np.concatenate([[0.0], 0.98 * np.sin(angle)]),
    "z": np.zeros(4),
    "mass": np.array([14.007, 1.008, 1.008, 1.008]),
    "atomic_number": np.array([7, 1, 1, 1], dtype=np.uint32),
}
saddle = molpy.Frame()
saddle.meta["units_style"] = "metal"
saddle.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
for key, value in columns.items():
    atoms.insert(key, value)
saddle["atoms"] = atoms

planar = atv.minimizer.Minimize(units="metal")
planar.set_evaluator(atv.semiempirical.AM1())
planar.set_optimizer(atv.minimizer.LBFGS())
planar.run(saddle, 200)  # the symmetric start stays planar

hessian = atv.vibration.Hessian()
hessian.set_units("metal")
hessian.set_evaluator(atv.semiempirical.AM1())
modes = hessian.run(saddle)

irc = Irc(step=0.05, f_tol=0.02)
irc.set_evaluator(atv.semiempirical.AM1())
irc.run(saddle, modes)
print(irc.forward_converged, irc.backward_converged)
print(irc.saddle_energy - irc.forward_final_energy)  # barrier, eV
end = irc.forward_image(irc.forward_updates)
```

Pass 3N mass-weighted numbers instead of the Hessian result to choose the
direction yourself. Reverse them to exchange the two branches. `run` raises
`ValueError` if the energy rises along the direction, because the start is
then no saddle for it. A branch ends when the largest atomic force falls
below `f_tol`, or after `max_steps`. Check each convergence flag and read the
residual with `forward_final_max_force` and `backward_final_max_force`.
`forward_coordinates` holds the path length from the saddle at every image.

## Following a fixed-image string

Use `StringMethod` to relax a fixed number of Cartesian images between
two endpoints. Use the same cell, units and atom order at both ends.
Match tags, species and force-field types when present. Unwrap periodic
coordinates first. Mount the forces with `set_evaluator`, as in the other
drivers. A Python function also works: it writes the energy and all three
force columns on the Frame it receives. This example follows the
dimensionless Müller–Brown surface between two wells. The Frame unit label
serves only for exchange.

```python
import molpy
import numpy as np
import atomiverse as atv


def well(x, y):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, value in zip("xyz", (x, y, 0.0)):
        atoms.insert(key, np.array([value]))
    frame["atoms"] = atoms
    return frame


def muller_brown(frame):
    atoms = frame["atoms"]
    dx = atoms["x"][0] - np.array([1.0, 0.0, -0.5, -1.0])
    dy = atoms["y"][0] - np.array([0.0, 0.5, 1.5, 1.0])
    a, b, c = np.array([[-1, -1, -6.5, 0.7], [0, 0, 11, 0.6], [-10, -10, -6.5, 0.7]])
    v = np.array([-200, -100, -170, 15]) * np.exp(a * dx**2 + b * dx * dy + c * dy**2)
    frame.meta["energy"] = float(v.sum())
    atoms["fx"] = np.array([-v @ (2 * a * dx + b * dy)])
    atoms["fy"] = np.array([-v @ (2 * c * dy + b * dx)])
    atoms["fz"] = np.zeros(1)


path = atv.path.StringMethod(n_images=21, step=0.002, max_iter=80, f_tol=0.2)
path.set_evaluator(muller_brown)
updates = path.run(well(-0.558, 1.442), well(0.623, 0.028))
peak = max(range(path.n_images), key=path.energy)
print(updates, path.converged, path.max_energy(), path.image(peak)["atoms"]["x"])
print(path.projected_force(peak))
```

Each update moves interior images along the perpendicular physical force,
limiting the displacement to a quarter of the distance between the two
neighbors when that distance is positive. It then redistributes the images
at equal arc intervals along the resulting polyline. The endpoints stay
fixed. The method stops after the first update whose input forces have
maximum perpendicular norm below `f_tol`, or at `max_iter`. It reevaluates
the final coordinates in either case. `projected_force` returns the search
direction of the last update, `image` the physical force. This example
reaches the budget. Its peak is a sampled energy near the saddle. Locating a
stationary point requires further refinement.

`CudaStringMethod` keeps the band and its forces on the device. It takes
`BondHarmonic` and the device evaluators of a CUDA build that support graph
capture. Python functions require the CPU class. The product of image and
particle counts must fit within 715827882 entries on CUDA.

## Growing a string from both ends

Use `atv.path.GrowingString` when you know a useful distance between new
images but want the path to determine the image count. This example needs
`ATV_BUILD_PATH`. In metal units the potential is
$V=(x^2-1)^2+(y^2+z^2)/2$. Any continuous path between the minima must
cross $x=0$, where $V$ is at least 1 eV. The straight string passes through
the origin and reaches exactly that barrier.

```python
import molpy
import numpy as np

import atomiverse as atv


def endpoint(x):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([x], dtype=float))
    for key in ("y", "z"):
        atoms.insert(key, np.zeros(1))
    frame["atoms"] = atoms
    return frame


def well(frame):
    atoms = frame["atoms"]
    x, y, z = (np.asarray(atoms[k]) for k in "xyz")
    frame.meta["energy"] = float(np.sum((x**2 - 1) ** 2 + (y**2 + z**2) / 2))
    atoms["fx"], atoms["fy"], atoms["fz"] = 4 * x * (1 - x**2), -y, -z


band = atv.path.GrowingString(spacing=0.3, step=0.01, max_iter=100, f_tol=1e-9)
band.set_evaluator(well)
sweeps = band.run(endpoint(-1), endpoint(1))
if not band.joined or not band.converged:
    raise RuntimeError("Increase the sweep budget or inspect the images")
print(sweeps, band.n_images, band.max_energy() - band.energy(0))  # 4, 9, 1 eV
```

This Cartesian variant of the double-ended growing string (Peters, Heyden,
Bell and Chakraborty, *J. Chem. Phys.* **120**, 7877, 2004) works on mobile
coordinates. Supply distinct endpoints in the same continuous Cartesian
coordinate system and row order. To lock whole atoms, give both Frames
the same int32 `atoms.fixed` flags and bit-identical locked positions.
For pair interactions, register a neighbor list with `set_neighbor`.

Let $h$ be `spacing`, $L,R$ the current tips, $d=\|R-L\|$ and $t=(R-L)/d$.
While $d>2h$, each sweep inserts $L+ht$ and $R-ht$ using the same tips.
Only the new images relax, once each. For normal force
$P=F-t(t\cdot F)$, the displacement is
$P\min(\mathrm{step},h/(2\|P\|))$ or zero when $P=0$.
Together the two relaxations can restore at most $h$ of the $2h$ closed
by insertion. Earlier images stay frozen during growth.

The next sweep joins the chains with one midpoint and redistributes
the images at equal arc intervals along the polyline. As in the simplified
string method (E, Ren and Vanden-Eijnden, *J. Chem. Phys.* **126**, 164103,
2007), all interior images then use the same snapshot. Each tangent follows
the chord between neighboring images. A step along the normal force is
limited to a quarter of the chord length. A zero chord retains the whole
mobile force without that limit. Each update redistributes and reevaluates
the string. The growth distance need not equal the final chord lengths.
For $M$ images of $N$ atoms the band uses $O(MN)$ storage. Each joined
force check costs $M$ evaluations plus $O(MN)$ work for the geometry.

`max_iter` counts paired insertions and joined sweeps. The first joined
sweep checks the redistributed band and takes one step if needed.
Convergence requires every interior normal force norm strictly below
`f_tol` on the returned images. Zero disables early convergence. If the
budget expires during growth, `joined` and `converged` are both false.
The images then describe two evaluated chains in path order, with a gap
between their tips. Their maximum energy can miss the barrier.

## Finding a barrier with climbing-image NEB

A band can follow a potential supplied by Python with no bonds. Here
two callbacks add the terms of \(V=(x^2-1)^2+y^2\). Six images miss the
saddle in the initial interpolation. After five ordinary steps the
highest interior image climbs to \(x=0\).

```python
import molpy
import numpy as np

import atomiverse as atv


def site(x):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1], dtype=np.int32))
    atoms.insert("mass", np.ones(1))
    atoms.insert("x", np.array([x], dtype=float))
    atoms.insert("y", np.zeros(1))
    atoms.insert("z", np.zeros(1))
    frame["atoms"] = atoms
    return frame


def well(frame):
    a = frame["atoms"]
    x = a["x"]
    frame.meta["energy"] = float(np.sum((x**2 - 1) ** 2))
    a["fx"] = 4 * x * (1 - x**2)
    a["fy"] = np.zeros_like(x)
    a["fz"] = np.zeros_like(x)


def transverse(frame):
    a = frame["atoms"]
    y = a["y"]
    frame.meta["energy"] = float(np.sum(y**2))
    a["fx"] = np.zeros_like(y)
    a["fy"] = -2 * y
    a["fz"] = np.zeros_like(y)


band = atv.path.NEB(site(1), 6, 2.0, climb_after=5, ftol=1e-13)
band.set_evaluator(well, continuous=True)
band.set_evaluator(transverse, continuous=True)
band.run(site(-1), 500)
assert band.converged
print(band.images[band.climbing_image].meta["energy"] - band.images[0].meta["energy"])  # 1 eV
```

With `continuous=True` each function sees continuous coordinates in a fresh Frame. Keep the
atoms, order, positions and units unchanged. Supply energy and all force
components every time. A six-component virial is optional. For a system
with LJ interactions, append `atv.potentials.pair.LJCut` with
`set_evaluator` and call `band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))`
for cutoffs up to 2.5 Å. Wrapping for the list leaves these callbacks
unchanged. The total energy includes the callbacks, while `energy_pair`
and `energy_bond` report the native terms alone.

This quartic bond has minima at lengths of 1 and 3 Å. Stretch it about its center
using six images. The initial interpolation misses the saddle at 2 Å.
Build with `ATV_BUILD_PATH` and `ATV_BUILD_CLASS2` for this example.

```python
import molpy
import numpy as np

import atomiverse as atv


def endpoint(r, y=0.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([41, 7], dtype=np.int32))
    atoms.insert("x", 10 + np.array([-r / 2, r / 2]))
    atoms.insert("y", 10 + np.array([-y / 2, y / 2]))
    atoms.insert("z", np.full(2, 10.0))
    atoms.insert("mass", np.ones(2))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


band = atv.path.NEB(endpoint(3), n_images=6, spring_k=2.0, ftol=1e-8)
bond = atv.potentials.bond
potential = bond.Class2([bond.Class2Coeff(1, 2.0, -2.0, 0.0, 1.0)])
band.set_evaluator(potential)
band.run(endpoint(1), max_iter=250)
if not band.converged:
    raise RuntimeError("The band needs more iterations")
saddle = band.images[band.climbing_image]
print(saddle.meta["energy"] - band.images[0].meta["energy"])  # 1 eV
```

To steer the starting path away from the straight line, use the same
bond and supply three interior Frames in path order. The band now has
five images. Inspect the first evaluation with a budget of one iteration.

```python
interior = [endpoint(1, 0.75), endpoint(1.875, 1), endpoint(2, 1.5)]
curved = atv.path.NEB(endpoint(2.875), interior_images=interior, spring_k=2.0, climbing=False)
curved.set_evaluator(potential)
curved.run(endpoint(1), max_iter=1)
print(curved.images[2].meta["energy"])  # -0.031005859375 eV
print(curved.images[2]["atoms"]["fx"])  # projected forces in eV/Å
```

The constructor copies the final and interior Frames. Each run starts
from those coordinates and the supplied initial Frame. Use finite Cartesian
positions in Å for `metal` units and a spring constant in eV/Å². Choose the
periodic copies yourself and keep adjacent images distinct. Match tags,
types, species, bond topology, cell and units throughout. Atom rows can
change order because the band follows tags.

The endpoints stay fixed. Each image contains the physical energy and
**projected** forces at the last evaluated positions. Inspect `converged`
even when `run` returns the full budget. With `climbing=False` the band
can converge with the saddle between images, underestimating the barrier.

### Using a callable or a pair potential

A band can also start from tagged Frames without bonds. In the first
example a function evaluates the double well $V=(x^2-1)^2$ on the
$x$ axis. It writes the physical energy and all three force components
to a private Frame on every call. The second example uses a periodic
Lennard-Jones pair potential. Two anchors remain fixed as the mobile
atom passes between them. The energy at the saddle includes the
interaction between the anchors.

```python
import atomiverse as atv
import molpy
import numpy as np


def sites(xyz, fixed=None):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    n = len(xyz)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint32))
    atoms.insert("mass", np.ones(n))
    for key, values in zip("xyz", np.asarray(xyz, float).T, strict=True):
        atoms.insert(key, values.copy())
    if fixed is not None:
        atoms.insert("fixed", np.array(fixed, np.int32))
    f["atoms"] = atoms
    return f


def well(frame):
    atoms = frame["atoms"]
    x = np.asarray(atoms["x"])
    frame.meta["energy"] = float(np.sum((x**2 - 1) ** 2))
    atoms["fx"] = 4 * x * (1 - x**2)
    atoms["fy"] = np.zeros_like(x)
    atoms["fz"] = np.zeros_like(x)


def barrier(band, start):
    band.run(start, max_iter=10)
    if not band.converged:
        raise RuntimeError("Band did not converge")
    return band.images[band.climbing_image].meta["energy"] - band.images[0].meta["energy"]


band = atv.path.NEB(sites([[1, 0, 0]]), 5, spring_k=2.0, climb_after=0)
band.set_evaluator(well)
print(barrier(band, sites([[-1, 0, 0]])))  # 1 eV

a = np.sqrt(2 ** (1 / 3) - 1)
start, end = [sites([[0.25, 3, 4], [0.25, 5, 4], [0.25 + t, 4, 4]], [1, 1, 0]) for t in (-a, a)]
band = atv.path.NEB(end, 5, spring_k=2.0, climb_after=0)
band.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
print(barrier(band, start))  # 2 eV
```

Each mobile–anchor distance changes from $2^{1/6}$ Å to 1 Å.
The energy shift cancels in the difference. Choose continuous endpoint
coordinates for interpolation, even across a periodic boundary.
By default, a callable added to the pair example sees the same working
positions as the pair term. When the neighbor list rebuilds, the callback
sees the first image’s mobile atom at `8.25 - a` Å, while `band.images[0]`
keeps `0.25 - a` Å. The callback inherits any `ix`, `iy`, `iz` flags from
the initial Frame. Use a periodic function of position here because
those flags do not record the wrap.

## Locking a substrate

For a fixed-cell path on one rank, put an int32 `fixed` column on
both endpoints and every supplied interior image. Use 1 for an anchor and
0 for a mobile atom. Keep at least one mobile atom. Omit the column everywhere to move
all atoms. The mask locks all three coordinates together. Supply finite,
bit-identical anchor positions, including the sign of zero. For a neighbor
list, choose anchors that stay unchanged under periodic wrapping.

In this example the first atom stays at 4 Å as the second crosses a
quartic barrier. The string samples the saddle at its middle image.
The six-image climbing band starts with the saddle between images.
Build with `ATV_BUILD_PATH` and `ATV_BUILD_CLASS2`.

```python
import atomiverse as atv
import molpy
import numpy as np

start = molpy.Frame()
start.meta["units_style"] = "metal"
start.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([41, 7], dtype=np.int32))
atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
atoms.insert("x", np.array([4.0, 5.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("mass", np.ones(2))
start["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
start["bonds"] = bonds
end = start.copy()
end["atoms"]["x"] = np.array([4.0, 7.0])
bond = atv.potentials.bond
term = bond.Class2([bond.Class2Coeff(1, 2.0, -2.0, 0.0, 1.0)])

string = atv.path.StringMethod(9, f_tol=1e-10)
string.set_evaluator(term)
string.run(start, end)
band = atv.path.NEB(end, 6, spring_k=2.0, ftol=1e-10)
band.set_evaluator(term)
band.run(start, 250)
assert string.converged and band.converged
print(string.max_energy() - string.energy(0))  # 1 eV
print(band.images[band.climbing_image].meta["energy"] - band.images[0].meta["energy"])
```

The string requires matching row order and tags. NEB matches the mask
and positions by tag and returns images in start order. Both methods
use all atoms for energy and only mobile coordinates for path geometry.
For the string, `f_tol` bounds each image's full perpendicular force
norm. Inspect `image(i)` for physical reactions and `projected_force(i)`
for the last search force. For NEB, `ftol` bounds the largest individual
mobile atom's projected force norm. Its images report zero force on anchors.
