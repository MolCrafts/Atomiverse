# Polarizable and fluctuating-charge models

Classical polarization and charge-response models for electrolytes, molten
salts and electrode cells. Each is a Component on `cpu::md::MD` (or
`cpu::Evaluate` for a single point). A constructor takes the model; `set_*`
calls tune it.

- `cpu::PimInducedDipole{cutoff, alpha_by_type}` with `set_damping(thole_a, tt_b)`,
  `set_convergence(tol)` and `set_max_iter(n)`
  — `Potential`: Polarizable Ion Model (PIM) self-consistent induced dipoles,
  polarization energy, Hellmann–Feynman forces and virial (into `kStress`).
- `cpu::PimXlDipole{cutoff, alpha_by_type, xl_order}` — `Potential`: the same PIM with an extended-Lagrangian
  (iEL/SCF) warm start for the SCC.
- `cpu::md::QEq(cutoff)` + `set_type(type, chi, eta)` — charge equilibration,
  default `pre_force` order −50.
- `cpu::md::ConstPotMaZe(eta)` — mass-zero constrained (MaZe) electrode-charge
  dynamics, default `pre_force` order −50.

See the [electrode roadmap](../../roadmap/electrodes.md#3-polarizable-coupling) for backend coverage.

Record of the comparison with the reference program: [`regressions/md/polarizable/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/polarizable).

## Common setup

- **Build:** `-DATV_BUILD_MD=ON`.
- **References.** QEq is compared with the LAMMPS QEQ package. Bulk PIM and
  MaZe charge dynamics are compared with MetalWalls, **git c8ad175d** (release
  branch), where MetalWalls can express the model, and with closed-form
  literature evaluations where it cannot.
- **Unit bridge** (MetalWalls is atomic units, Atomiverse metal units):
  1 Bohr = 0.529177210903 Å; 1 Ha = 27.211386245988 eV;
  1 Ha/a₀ = 51.42208619083 eV/Å; 1 Eh/e = 27.211386245988 V;
  1 fs = 41.341373335182 a.u. (CODATA-2018, the constants MetalWalls prints in
  its own headers).
- **Run units.** Select `metal` on the driver (its default is `lj`): the
  Coulomb constant is then `units::coulomb`, 14.3996454784879 eV·Å/e², and times
  are in ps.

### Self-consistent dipoles in Python

Use `atv.potentials.pair.PimInducedDipole` with a local driver that holds the
whole frame. This example uses `metal` units. It evaluates the polarization of a pair, then
takes one 1 fs step under its polarization forces alone. For a full ion
model, add permanent charge–charge Coulomb and short-range interactions
as separate evaluators.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(50)
atoms = molpy.Block()
for axis, offset in zip("xyz", (1, -2, 2), strict=True):
    atoms.insert(axis, np.array([10.0, 10.0 + offset]))
    atoms.insert("v" + axis, np.zeros(2))
atoms.insert("mass", np.full(2, 12.0))
atoms.insert("tag", np.array([17, 3], dtype=np.int32))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
frame["atoms"] = atoms

pim = atv.potentials.pair.PimInducedDipole(20.0, [1.0, 1.5])
pim.set_damping(0.39, tt_b=1.5)
pim.set_convergence(1e-14)
pim.set_max_iter(500)

single = atv.Evaluate(units="metal")
single.set_neighbor(atv.neighbor.NeighborList(pim.cutoff, 0.5))
single.set_evaluator(pim)
single.run(frame)
print(pim.last_pol_energy)  # about -0.05083657 eV
moments = np.column_stack([frame["atoms"]["induced_dipole_" + axis] for axis in "xyz"])
print(moments[0])  # e·Å for the first input atom (tag 17)

md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
md.set_neighbor(atv.neighbor.NeighborList(pim.cutoff, 0.5))
md.set_evaluator(pim)
md.run(frame, 1)
print(pim.last_pol_iters, pim.last_pol_energy)
```

Supply `charge` and an unsigned `type_id` for each atom. Types index
`alpha_by_type` starting at zero. A site with zero or unlisted polarizability
contributes its charge to the field and has zero induced dipole. The neighbor
list must cover the cutoff. Only the nearest image of each other atom inside
the cutoff contributes, even in small boxes.

Choose the parameters in the driver's units, even when the input Frame uses
a different style.

| Quantity | Run unit | `metal` example | `nano` |
| --- | --- | --- | --- |
| Cutoff | length | Å | nm |
| Polarizability | length³ | Å³ | nm³ |
| Tang–Toennies inverse range `tt_b` | inverse length | Å⁻¹ | nm⁻¹ |
| Tolerance `tol` and moments `last_mu` | charge × length | e·Å | e·nm |

The default Thole factor is 0.39 (dimensionless). Tang–Toennies damping
is off by default. Use `set_damping(None, 1.5)` for Tang–Toennies alone
or `set_damping(None)` for bare interactions. Thole screening requires
two polarizable sites. After a damping or convergence change, MD recomputes
the initial forces before the next velocity update.

The iteration stops when every dipole component changes by less than
`tol` (default 10⁻¹⁰ in run units). A nonfinite update or failure to converge
within `max_iter` (default 100) raises `RuntimeError`. A failed solve
leaves `last_pol_converged` false and the snapshot arrays empty.

Both drivers write `induced_dipole_x`, `induced_dipole_y` and
`induced_dipole_z` to `frame["atoms"]` in the original atom order and the
Frame's charge × length units. The evaluator returns independent copies
of `last_mu` and `dipole_tags` in solver order, which may differ after
neighbor sorting. For example, a `nano` run on a `metal` Frame returns
`last_mu` in e·nm and writes the atom columns in e·Å.

In the example, `last_pol_energy` is the polarization contribution in eV.
The Frame accumulates total energy, forces in eV/Å and the virial
in `frame.meta["stress"]` in eV, ordered xx, yy, zz, xy, xz, yz.

### Evaluate an induced dipole pair

Use a single device with a cluster neighbor list covering the real-space
cutoff. Keep the atom count fixed throughout a CUDA run. If the count
changes, start a new run to rebuild the solver and neighbor list.

This CUDA C++20 example sets a Tang–Toennies range of 1.5 Å⁻¹
and Thole parameter 0.39. Type zero is unused. The two polarizabilities
are 1 and 1.5 Å³. The result is about −0.05083657 eV.

```cpp
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = frame.span(kAtom_type)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = i ? -1 : 1;
        frame.span(kAtom_x)[i] = 10 + i;
        frame.span(kAtom_y)[i] = 10 - 2 * i;
        frame.span(kAtom_z)[i] = 10 + 2 * i;
    }
    ATV::cuda::PimInducedDipole pim(20, {0, 1, 1.5});
    pim.set_damping(/*thole_a=*/0.39, /*tt_b [1/Å]=*/1.5);
    pim.set_convergence(1e-12);  // [e·Å]
    pim.set_max_iter(500);
    ATV::cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(ATV::cuda::NeighborList{20, 0.5});
    eval.set_evaluator_ref(pim);
    eval.build();
    eval.run(frame);
    std::cout << pim.last_pol_energy() << " eV" << std::endl;
}
```

After the run, match the xyz triples in `last_mu()` to `dipole_tags()`.
The solver stops at the first update whose largest absolute component
change is below `tol()` in e·Å. A nonfinite update or exhausted
iteration budget raises an error at retrieval.

### PIM physics (shared by the three PIM sections)

Applequist isotropic induced-dipole SCC. Each atom type carries a
polarizability \(\alpha\) [Å³]; for sites \(i\):

\[
\boldsymbol{\mu}_i=\alpha_i\mathbf{E}_i^{\mathrm{tot}},\quad
\mathbf{E}_i^{\mathrm{tot}}
  =\mathbf{E}_i^{\mathrm{perm}}
  +\sum_{j\neq i}\mathbf{T}_{ij}\cdot\boldsymbol{\mu}_j
\]

\[
E_{\mathrm{pol}}
  =-\tfrac12\sum_i\boldsymbol{\mu}_i\cdot\mathbf{E}_i^{\mathrm{perm}}
  \quad\text{[eV]}
\]

The permanent field \(\mathbf{E}^{\mathrm{perm}}\) is the Coulomb field of Frame
point charges (min-image, real-space cutoff). Mutual induction uses the dipole
interaction tensor with optional **Thole** exponential screening
(\(u = a\,r/(\alpha_i\alpha_j)^{1/6}\), factors \(\lambda_3,\lambda_5,\lambda_7\);
Thole 1981, van Duijnen–Swart form). Optional **Tang–Toennies** damping
\(f_n(br)\) multiplies the same kernels when `tt_b` is set. Forces are
Hellmann–Feynman at converged SCC (charge–dipole + dipole–dipole). Permanent
charge–charge Coulomb is **not** included — pair it with `PairCoulCut` / PME;
double-counting is a user composition error. The SCC throws on any unconverged
step. `E_pol` is MetalWalls' own bulk-PIM energy: MetalWalls minimises
\(U = U_{qq} + U_{q\mu} + U_{\mu\mu} + \sum|\mu|^2/2\alpha\), which at the
stationary point equals \(U_{qq} - \tfrac12\sum\mu\cdot E^{\mathrm{perm}}\), so
\(E_{\mathrm{pol}}^{\mathrm{MW}}\) = Coulomb(polarizable run) − Coulomb(same
geometry, \(\alpha = 0\)).

What MetalWalls cannot express: it has **no Thole damping** (its only multipole
screening is Tang–Toennies on the charge→dipole field with a per-pair
intensity, a different form from `tt_b`), and it is always Ewald-periodic (no truncated-Coulomb mode).
MetalWalls-comparable configurations therefore use no damping
(`set_damping(std::nullopt)`) and an isolated-limit extrapolation.

**Cost per SCC iteration.** Both solvers visit the pairs of the mounted
neighbor list and refuse to run without one: the CPU solver atom pairs, the
CUDA solver cluster pairs. At fixed density and cutoff the number of
neighbors stays bounded, so the work grows as \(O(N)\).

**Shared PIM limitations.** Bulk only; for dipoles coupled to electrode
charges see
[`dipole-electrode-joint`](md-constant-potential.md#dipole-electrode-joint);
isotropic \(\alpha\) by type (no Drude
oscillators, no permanent multipoles beyond Frame charges); real-space cutoff
only — there is no long-range path for the induced-dipole field (pairing with
`CoulLong`/PME extends only the permanent charge–charge term).

### References

- A. Marin-Laflèche et al., *J. Open Source Softw.* **5**(53), 2373 (2020) (MetalWalls), DOI [10.21105/joss.02373](https://doi.org/10.21105/joss.02373)
- B. T. Thole, *Chem. Phys.* **59**, 341 (1981); van Duijnen & Swart, *J. Phys. Chem. A* **102**, 2399 (1998) (exponential damping)
- J. Applequist, J. R. Carl, K.-K. Fung, *J. Am. Chem. Soc.* **94**, 2952 (1972) (isotropic damped point-dipole SCC)
- Capability map: [metalwalls-capability-map.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md)

## Aspherical ion models (AIM and DAIM)

Use `atv.potentials.pair.AsphericalIon` to relax the short-range shape of
one deformable species in a cage of rigid ligands. Each oxygen has a signed
radius change $s$ and a vector $\boldsymbol\nu$ pointing toward extension.
Omit `eta` for the dipolar model (DAIM). Supply a positive finite `eta`
in inverse bohr for AIM, which also relaxes a symmetric traceless tensor
$\kappa$ of lengths. Charges and electric dipoles require separate terms.

For a ligand at displacement $r\mathbf u$ from oxygen, set
$\rho=r-s-\mathbf u\cdot\boldsymbol\nu-(3\mathbf u\mathbf u^T-I):\kappa$.
For DAIM set $\kappa=0$. In atomic units the unlike pair
contributes $P(\rho)+V(r)$, where

$$
\begin{aligned}
P(\rho)&=A e^{-a\rho}+B e^{-k\rho},\\
V(r)&=H e^{-hr}-\sum_{l=6,8} C_l f_l(m_l r)/r^l,\\
f_l(x)&=1-e^{-x}\sum_{j=0}^l x^j/j!.
\end{aligned}
$$

Oxygen pairs use only their own $V$. Rigid pairs contribute zero. Each
oxygen contributes the absolute self energy

$$
2D\cosh(\beta s)+\exp(\zeta^2|\boldsymbol\nu|^2)-1
+\exp(\eta^2\kappa:\kappa)-1.
$$

The quadrupolar self energy vanishes for DAIM. The double contraction counts
both entries of each off-diagonal pair. An isolated oxygen contributes $2D$.
See [Jahn and Madden, Eqs. 5–6](https://doi.org/10.1016/j.pepi.2007.04.002).
Use the nearest periodic image on a single process and a strict cutoff
with no shift or tail correction.

Each gap depends on one oxygen, so the minimization splits into independent
Newton solves with four variables for DAIM and nine for AIM. Write
$\kappa=\sum_m x_m E_m$ in a Frobenius-orthonormal basis consisting of
$\mathrm{diag}(1,-1,0)/\sqrt{2}$, $\mathrm{diag}(-1,-1,2)/\sqrt{6}$ and
three symmetric off-diagonal pairs with entries $1/\sqrt{2}$. Then
$\kappa:\kappa=\sum_m x_m^2$. Append the five components
$3\mathbf u^T E_m \mathbf u$ to $w=(1,\mathbf u)$ for AIM. With $S=-P'(\rho)$,
each ligand adds $S w$ to the gradient and $P'' w w^T$ to the Hessian.
Adding the positive self curvature gives a positive definite block.
For a vector of dipole or tensor coordinates $y$ with squared inverse length
$\lambda=\zeta^2$ or $\eta^2$, the self gradient is
$2\lambda\exp(\lambda|y|^2)y$ and its Hessian is
$2\lambda\exp(\lambda|y|^2)(I+2\lambda yy^T)$.
Each iteration costs linear time in the local neighbor count. Backtracking
controls the step. The default limit is 50 steps and the maximum absolute
gradient must reach $10^{-13}$ Ha/bohr. Set `max_iter` and `tol` at construction.
Failure raises an exception and preserves the last successful shape results.

At stationarity the ligand force includes a transverse contribution from
rotation of $\mathbf u$,

$$
\mathbf F=(S-V'(r))\mathbf u-
\frac{S}{r}(I-\mathbf u\mathbf u^T)(\boldsymbol\nu+6\kappa\mathbf u).
$$

The opposite force acts on oxygen. The pair adds $r\mathbf u\otimes\mathbf F$
to the configurational virial, stored without volume division as xx, yy, zz, xy, xz, yz in
`frame.meta["stress"]`.

### A distorted Si cage

This example uses [Serva et al., Eqs. 6–10 and Tables I and III](https://doi.org/10.1063/5.0029702).
Supply the coefficients in atomic units and the cutoff in run length units.
Use nonnegative type indices and a nonempty ligand table with one row per
distinct rigid `type_id`. Exclude the deformable `ion_type` from this table.

All coefficients must be finite. The self parameters `D`, `beta`, `zeta`
and both gap pairs `A`, `a`, `B`, `k` must be positive. In every radial
interaction, `H`, `C6` and `C8` must be nonnegative. Zero disables that
term, but `h`, `m6` and `m8` must still be positive. Use a positive finite
`cutoff` and `tol` and a positive integer `max_iter`.

Read the constructor settings through properties of the same names.
`term.ligands` returns a copy. With metal units the Frame reports eV and
eV/Å. The shape properties return copies in bohr in Frame order, with
zeros on the rigid sites. `shape_tensors` has shape `(N, 6)` in the same
order as the virial and returns zeros for DAIM.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å
n, p, q = np.array([[2, 2, 1], [1, -2, 2], [2, -1, -2]]) / 3
xyz = np.array([[0, 0, 0], 2.9 * n, -3.6 * n, 3.2 * p, -3.2 * p, 3.2 * q, -3.2 * q])
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(24 * bohr)
atoms = molpy.Block()
atoms.insert("type_id", np.array([0] + [1] * 6, dtype=np.uint64))
for key, col in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, (12 + col) * bohr)
frame["atoms"] = atoms

pair = atv.potentials.pair
oxygen = pair.DipolarShape(0.5287, 1.5723, 1.6838)
oo = pair.IonRadial(970.7, 2.674, 68.2, 783, 1, 1)
sio = pair.IonRadial(2930.9, 3.906, 2, 25, 2.2, 2.2)
silicon = pair.IonLigand(37.15, 1.499, 47863, 9.921, sio)
term = pair.AsphericalIon(4 * bohr, 0, oxygen, oo, {1: silicon})
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy"], term.radius_changes[0], term.shape_vectors[0])
```

The radius contracts by about 0.47645 bohr. The vector points away
from the closest Si, with components approximately
$(-0.023902,-0.023902,-0.011951)$ bohr.

### Adding quadrupolar deformation

Continue with the same Frame and use illustrative atomic-unit parameters.
Here both radial terms are disabled so that the deformation controls the
entire pair interaction. These coefficients demonstrate the API and do
not represent a fit to silica.

```python
radial = pair.IonRadial(0, 1, 0, 0, 1, 1)
ligand = pair.IonLigand(1, 1, 1, 2, radial)
aim = pair.AsphericalIon(4 * bohr, 0, pair.DipolarShape(1, 1, 1), radial, {1: ligand}, eta=2)
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(aim.cutoff, 0.3))
driver.set_evaluator(aim)
driver.run(frame)
print(frame.meta["energy"], aim.shape_tensors[0])
```

## pim-induced-dipole-bulk — Bulk PIM induced dipoles, two-site ion pair {#pim-induced-dipole-bulk}

### Summary

The base PIM pin: a two-site charged ion pair evaluated by
`cpu::PimInducedDipole` on `cpu::Evaluate` (`add_ref` at
`evaluate::Phase::evaluate`). Gate A compares the undamped model
(no Thole damping) with MetalWalls extrapolated to the isolated
limit; Gate B pins the Thole-damped model (`thole_a = 0.39`) against the
closed-form Applequist/Thole solution (a literature pin, not a MetalWalls
number).

### System

| Item | Setting |
| ---- | ------- |
| Geometry | 2 sites: A at origin, B at \((3,0,0)\) Å |
| Charges | \(q_A=+1\,e\), \(q_B=-1\,e\) |
| Types / \(\alpha\) | type 1 → \(\alpha=1.0\) Å³; type 2 → \(\alpha=1.5\) Å³ (`alpha_by_type={0,1.0,1.5}`) |
| Box | cubic \(L=50\) Å (min-image ≡ free space at this spacing) |
| Cutoff | 20 Å |
| Gate A | no damping, tolerance 1e-14 e·Å, at most 500 iterations |
| Gate B | Thole \(a = 0.39\), no Tang–Toennies damping, tolerance \(10^{-12}\) e·Å, at most 200 iterations; converges in 8 iterations |

MetalWalls twin (atomic units): r = 5.669178373877311 a₀, L =
94.486306231288509 a₀, α(A) = 6.748334494600375 a₀³, α(B) =
10.122501741900562 a₀³, `coulomb_rcut 47.0` a₀ (Ewald, rtol = ktol = 1e-15),
`dipoles_minimization cg 1.0e-14 500`. MetalWalls requires a `damping` block
when `polarizability > 0`; the twin declares
`tt_pair … c = 0.0`, which is exactly undamped. MetalWalls was run over
L = 50, 100, 200, 400, 800, 1600, 3200 Å and Richardson-extrapolated in
\(1/L^3\) (the neutralising-background term \(-\tfrac{2\pi}{3V}r^2\) is the only
difference from the isolated pair); the ladder is stationary to 8e-13 over the
last three doublings.

### Usage

```cpp
cpu::Frame frame(2);
frame.span(kAtom_x)[0] = 0.0;
frame.span(kAtom_y)[0] = 0.0;
frame.span(kAtom_z)[0] = 0.0;
frame.span(kAtom_x)[1] = 3.0;
frame.span(kAtom_y)[1] = 0.0;
frame.span(kAtom_z)[1] = 0.0;
frame.span(kAtom_charge)[0] = 1.0;
frame.span(kAtom_charge)[1] = -1.0;
frame.span(kAtom_type)[0] = 1;
frame.span(kAtom_type)[1] = 2;
frame.span(kAtom_mass)[0] = frame.span(kAtom_mass)[1] = 1.0;
frame.span(kAtom_tag)[0] = 1;
frame.span(kAtom_tag)[1] = 2;
frame.box = cpu::Box::cubic(50.0);

cpu::PimInducedDipole pim(/*cutoff [Å]=*/20.0,
                          /*alpha_by_type=*/{0.0, 1.0, 1.5});
pim.set_convergence(1e-12);  // [e·Å]
pim.set_max_iter(200);
// Thole damping with a = 0.39 is the default; set_damping(0.39, b) adds Tang–Toennies.

cpu::Evaluate eval;
eval.set_units("metal");
eval.set_neighbor(cpu::NeighborList<>{20.0, 0.5});
eval.on(evaluate::Phase::evaluate).add_ref(pim);
eval.build();
eval.run(frame);

const double E = frame.meta.get(kEnergy);           // [eV]
const double e_pol = pim.last_pol_energy();         // [eV]
const int iters = pim.last_pol_iters();
const bool ok = pim.last_pol_converged();
// induced dipoles: pim.last_mu() packed xyz [e·Å]; forces: kAtom_fx/fy/fz
```

### Validation

**Gate A — MetalWalls c8ad175d, no Thole damping, isolated limit.**

| Observable | MetalWalls pin (a.u.) | eV / Å units | Tol |
| ---------- | --------------------- | ------------ | --- |
| μ_A | **+2.3523561717334e-01** e·a₀ | +1.2448132780408e-01 e·Å | 1e-9 rel |
| μ_B | **+3.4109164490134e-01** e·a₀ | +1.8049792531618e-01 e·Å | 1e-9 rel |
| E_pol | **−8.9660039191731e-03** Ha | −2.4397739572766e-01 eV | 1e-7 rel |
| F_A,x = −F_B,x | **+6.7922032485569e-03** Ha/a₀ | +3.4926913376021e-01 eV/Å | 1e-7 rel |

The closed-form two-site solution with `units::coulomb` agrees with these numbers to
better than 1e-10 relative.

**Gate B — Thole/Applequist closed form, `thole_a = 0.39` (literature pin).**
Two-site Applequist SCC with van Duijnen/Swart exponential λ:
\(\lambda_3 = 1-e^{-u^3}\), \(\lambda_5 = 1-(1+u^3)e^{-u^3}\);
\(E^{\mathrm{perm}} = \lambda_3/r^2\), \(K = 3\lambda_5/r^3 - \lambda_3/r^3\),
\(\mu_A = \alpha_A(E+K\alpha_B E)/(1-\alpha_A\alpha_B K^2)\),
\(E_{\mathrm{pol}} = -\tfrac12 k(\mu_A+\mu_B)E\), re-derived independently from
the paper formulae.

| Quantity | Atomiverse / pin | Tol | Notes |
| -------- | ---------------: | --- | ----- |
| \(E_{\mathrm{pol}}\) [eV] | **−0.120409468148179** | \(\lvert\Delta E\rvert < 10^{-9}\) | `kEnergy` and `last_pol_energy()` |
| \(F_{A,x}\) [eV/Å] | **+0.040341074209072** | \(\lvert\Delta F_x\rvert < 10^{-8}\) | action–reaction with \(B\) |
| \(F_{B,x}\) [eV/Å] | **−0.040341074209072** | \(\lvert\Delta F_x\rvert < 10^{-8}\) | \(F_{A,x}+F_{B,x}=0\) |
| \(F_{*,y}\), \(F_{*,z}\) [eV/Å] | 0 | \(\lvert F\rvert < 10^{-12}\) | collinear geometry |
| \(\mu_{A,x}\) [e·Å] | 0.082882545215708481 | diagnostic | packed in `last_mu()` |
| \(\mu_{B,x}\) [e·Å] | 0.12342697961661356 | diagnostic | packed in `last_mu()` |
| SCC iterations | 8 | converged | tolerance \(10^{-12}\) e·Å |
| \(E_{\mathrm{pol}} < 0\) | true | exact | polarization stabilizes for \(\alpha\ge 0\) |

### Performance

The two-site case is below timer resolution, so the timing uses a 512-ion
disordered rocksalt PIM single point with the same species (q = ±1,
α = 1.0 / 1.5 Å³, L = 22.56 Å); single rank, single thread, best of 7 cold runs.

| | wall | iterations |
| --- | --- | --- |
| MetalWalls c8ad175d (`Melt dipoles computation` timer) | 8.0124e-02 s | 17 (preconditioned CG, Ewald) |
| Atomiverse `PimInducedDipole` launch | 6.17e-02 s | 35 (Jacobi, cutoff, scan over all pairs) |

The ratio is 0.77. This is not an equal-accuracy benchmark: the
two E_pol differ by 3.0 % because Atomiverse truncates at 11 Å with no
reciprocal-space dipole path while MetalWalls does the full Ewald sum, so 0.77
is a lower bound on the cost of real parity.

## pim-npt-polarizable-il — Bulk polarizable IL under NPT {#pim-npt-polarizable-il}

### Summary

A bulk polarizable ionic melt barostats on the **full** pressure including the
polarization contribution. `cpu::PimInducedDipole` accumulates the pair
decomposition of its Hellmann–Feynman forces into the Voigt virial

\[
W=\tfrac12\sum_{i\neq j}\mathbf r_{ij}\otimes\mathbf f_{ij}
\quad\text{(Voigt, eV, LAMMPS sign)}
\]

and sums it into `kStress`, the stress meta every barostat reads — so
`cpu::md::NoseHooverNH` (MTK, LAMMPS `fix npt iso` convention) sees
\(P_{\mathrm{pol}}=\mathrm{tr}(W)/(3V)\) alongside the LJ / Coulomb pair virials.
The check has three legs:

1. **PIM pin** — \(E_{\mathrm{pol}}\), all six Voigt virial components and
   \(P_{\mathrm{pol}}\) against an offline independent numpy implementation of
   the published Applequist/Thole equations.
2. **Stress additivity** — the LJ+coul/cut+PIM stack's trace minus the
   LJ+coul/cut stack's trace equals the pinned PIM trace.
3. **NPT product run** — a stretched toy ionic melt must contract, boundedly,
   with per-step SCC convergence and a finite MTK conserved quantity.

### System

| Item | Setting |
| ---- | ------- |
| Geometry | 4×4×4 simple-cubic rock-salt toy IL, \(d=2.35\) Å (compressed start), cubic \(L=9.4\) Å, \(N=64\) |
| Charges / types | \((-1)^{i_x+i_y+i_z}\): +1 cation (type 0, \(\alpha=0\)), −1 anion (type 1, \(\alpha=3.0\) Å³) |
| Symmetry breaking | `disp[a] = 0.15·sin(1.7·(i+1) + 2.3·a)` Å (a perfect rock-salt lattice has \(E_{\mathrm{pol}}\equiv 0\)) |
| PIM | cutoff 4.0 Å (min-image), `thole_a = 0.39`, no Tang–Toennies damping, tolerance \(10^{-13}\) e·Å, at most 1000 iterations (converges in 25 Jacobi iterations); \(k = 14.3996454784879\) eV·Å/e² |
| NPT leg | lattice **stretched** to \(d=2.9\) Å (\(L = 11.6\) Å, start tension \(P_0\approx-0.12\) eV/Å³); `PairLJCut{0.01 eV, 3.0 Å}` + `PairCoulCut` + PIM (`pol_tol` 1e-10, 500 iterations); `NoseHooverNH{T=800 K, τ_T=100 fs, P=0, τ_P=500 fs, dt=1 fs}` + `InitVelocity`, 250 steps |

The NPT leg starts stretched: a stretched ionic melt contracts onto the stiff
\(r^{-12}\) wall (self-limiting), while the compressed pin-leg density
(\(P_0\approx+0.88\) eV/Å³) would expand ballistically through the soft
attractive side. MTK equations of motion: Tuckerman 2006, Shinoda 2004.

### Usage

Pin leg — PIM alone, virial read from `kStress`:

```cpp
cpu::PimInducedDipole pim(/*cutoff [Å]=*/4.0,
                          /*alpha_by_type [Å³]=*/{0.0, 3.0});
pim.set_convergence(1e-13);  // [e·Å]
pim.set_max_iter(1000);
cpu::Evaluate eval;
eval.set_units("metal");
eval.set_neighbor(cpu::NeighborList<>{4.0, 0.3});
eval.on(evaluate::Phase::evaluate).add_ref(pim);
eval.build();
eval.run(f);

const double E_pol = f.meta.get(kEnergy);         // [eV]
const auto& W = f.meta.get(kStress);              // Voigt virial [eV]
const double P_pol = (W[0] + W[1] + W[2]) / (3.0 * f.box.volume());
```

NPT run of a frame `f2` holding the stretched lattice:

```cpp
cpu::PimInducedDipole pim2(4.0, {0.0, 3.0});
pim2.set_max_iter(500);
cpu::md::MD sim;
sim.set_units("metal");
sim.set_evaluator(cpu::PairLJCut{0.01, 3.0, 4.0});
sim.set_evaluator(cpu::PairCoulCut{4.0});
sim.set_evaluator_ref(pim2);
sim.set_neighbor(cpu::NeighborList<>{4.0, 0.3});
sim.set_integrator(cpu::md::NoseHooverNH{
    /*T_target [K]=*/800.0, /*tau_T [ps]=*/0.1,
    /*P_target [bar]=*/0.0, /*tau_P [ps]=*/0.5, /*dt [ps]=*/0.001});
sim.set_observer(cpu::md::InitVelocity{800.0, 20260727u});
sim.build();
sim.run(f2, 250);

const double H = f2.meta.get(kConserved);    // MTK conserved quantity [eV]
const double V1 = f2.box.volume();           // [Å³]
```

### Validation (reference: literature)

Pins come from an independent numpy implementation of the truncated
Hamiltonian `PimInducedDipole` implements, evaluated on the deterministic start
configuration.

| Quantity | Pin | Tol | Notes |
| -------- | ---------: | --- | ----- |
| \(E_{\mathrm{pol}}\) [eV] | **−8.69575015950823** | \(\lvert\Delta E\rvert \le 10^{-8}\) | `kEnergy` and `last_pol_energy()` |
| \(W_{xx}\) [eV] | **−10.6618440877375** | \(\lvert\Delta W\rvert \le 10^{-7}\) | Voigt on `kStress` |
| \(W_{yy}\) [eV] | **−12.1259146146609** | \(\le 10^{-7}\) | |
| \(W_{zz}\) [eV] | **−9.65785311421366** | \(\le 10^{-7}\) | |
| \(W_{xy}\) [eV] | **−0.232527150018931** | \(\le 10^{-7}\) | full off-diagonal, not just trace |
| \(W_{xz}\) [eV] | **−2.24692385838715** | \(\le 10^{-7}\) | |
| \(W_{yz}\) [eV] | **+1.37577448599797** | \(\le 10^{-7}\) | |
| \(P_{\mathrm{pol}}=\mathrm{tr}(W)/(3V)\) [eV/Å³] | **−0.0130212042838180** | \(\lvert\Delta P\rvert \le 10^{-10}\) | the pressure the barostat sees |
| Stress additivity [eV] | pinned PIM trace | \(\le 10^{-6}\) | PIM shares the barostat's `kStress` |
| SCC | converged (25 iters) | tolerance \(10^{-13}\) e·Å | throws on non-convergence |

Tolerances cover `std::sin` vs `np.sin` position ulps, summation order, and the
\(10^{-13}\) SCC tail.

**NPT leg invariants (not pins):** per-step SCC convergence, finite conserved
quantity \(H\), final \(E_{\mathrm{pol}} < 0\), contraction
(\(V_{\min} < 0.97\,V_0\)) that is bounded (\(0.5\,V_0 < V_{\min}\),
\(V_{\max} < 1.2\,V_0\)), finite positive final volume.

**MetalWalls cross-check.** On a cation–anion dimer (only one polarizable site,
no damping, so both codes evaluate the same kernel), MetalWalls' Ewald,
Richardson-extrapolated in \(1/L^3\), gives
\(E_{\mathrm{pol}} = -0.708234375674\) eV against the exact isolated value
\(-\tfrac12 k\alpha/d^4 = -0.708225581720832\) eV (1.2e-05, the two-point
extrapolation residual) — confirming the convention (sign, factor ½,
prefactor). On the 64-ion start configuration MetalWalls (full Ewald,
undamped) gives \(E_{\mathrm{pol}} = -1.682169167852\) eV and
\(P_{\mathrm{pol}} = -3.2121326023\times10^{-3}\) eV/Å³: the pin is **not
MetalWalls-expressible** (no Thole damping, no truncated-Coulomb mode in
MetalWalls), and the gap is the real-space truncation — the numpy result at
rc = 4.7 Å = L/2 already moves \(E_{\mathrm{pol}}\) to −4.892486014527 eV
(undamped) or −2.668325775904 eV (Thole), while Thole damping alone moves the
rc = 4.0 Å number by only 0.9 %. The truncated \(E_{\mathrm{pol}}\) of a
rock-salt lattice is not a converged physical quantity.

### Performance

Same 64-ion box as the NPT leg (d = 2.9 Å, L = 11.6 Å), 250 steps, MetalWalls at
the production tolerances of its `example/NaCl_PIM_NPT` (rtol 1.63e-5,
ktol 1e-7, CG dipoles 1e-7), `mpirun -n 1` vs ATV single rank,
`OMP_NUM_THREADS=1`.

| | wall clock | MD loop only |
| --- | --- | --- |
| MetalWalls (best of 3) | 0.83 s | 0.330 s |
| ATV (best of 5, all 3 legs) | 0.06 s | ≈0.055 s |
| **ratio ATV/MW** | **0.072** | **0.17** |

The ratio flatters ATV: MetalWalls does a full Ewald sum over charges,
charge–dipole and dipole–dipole plus a CG dipole solve, ATV a 4.0 Å-truncated
Jacobi SCC over all pairs plus LJ + coul/cut. This is not a
like-for-like kernel benchmark.

### Limitations

- **Toy IL, not a force field.** 64-ion rock-salt lattice with generic
  LJ + coul/cut; a production polarizable-IL parameterization (CL&Pol,
  Fumi–Tosi + PIM) needs its own
  force field. The 4.0 Å cutoff is not production electrostatics.
- **Isotropic NPT** (`NoseHooverNH` iso convention).

### References

- M. E. Tuckerman et al., *J. Phys. A* **39**, 5629 (2006); W. Shinoda et al., *Phys. Rev. B* **69**, 134103 (2004) (MTK NPT, LAMMPS `fix npt iso` convention)

## extended-lagrangian-dipoles — Extended-Lagrangian (iEL/SCF) PIM dipoles {#extended-lagrangian-dipoles}

### Summary

Cold-starting the induced-dipole SCC from \(\boldsymbol{\mu}=0\) every MD step
wastes iterations, and a truncated SCC pumps energy into the trajectory
because the converged dipole lags the nuclei. `cpu::PimXlDipole` is the
iEL/SCF extended-Lagrangian cure (Albaugh, Demerdash & Head-Gordon 2015) — the
classical-polarization analogue of XL-BOMD: an auxiliary dipole set
\(\boldsymbol{\mu}^{aux}\) follows time-reversible dissipative Niklasson
dynamics and warm-starts the SCC each step. Energy and forces written to the
Frame are always the owned `PimInducedDipole`'s SCC-converged Hellmann–Feynman
values — the scheme changes the guess dynamics, never the physics, so the fixed
point at a stationary geometry **is** the plain SCF PIM answer.

### Method

Auxiliary dipoles follow the dissipative Niklasson recursion (Table-I
coefficients, default order K = 5):

\[
\mu^{aux}_{n+1} = 2\mu^{aux}_n - \mu^{aux}_{n-1}
  + \kappa\,(\mu^{SCC}_n - \mu^{aux}_n)
  + \alpha \sum_{k=0}^{K} c_k\, \mu^{aux}_{n-k}
\]

Each MD step: (1) the SCC of the owned `PimInducedDipole` is warm-started from
\(\boldsymbol{\mu}^{aux}\) and converged to its tolerance; (2) \(E_{\mathrm{pol}}\)
[eV] and Hellmann–Feynman forces land on the Frame; (3) the auxiliary dynamics
advances with the converged \(\boldsymbol{\mu}^{SCC}\). The
iEL/SCF properties checked below are: the XL trajectory tracks the
Born–Oppenheimer (cold-SCF) dipole surface, warm starts are strictly cheaper
than cold SCC, and \(\mathrm{KE} + E_{\mathrm{pol}}\) is conserved as well as by
the cold-SCF run.

### Usage

`solver()` reaches the owned SCC solver, to set its damping, tolerance and iteration cap;
`propagator()` the Niklasson propagator; `reset()` drops the auxiliary history
at a geometry discontinuity. If the local atom count changes, XL automatically
discards its history on the next regular MD step and uses a cold start.

Resetting XL history does not resize the SCC workspace. At build time,
`cpu::PimInducedDipole` reserves space for `max(64, frame.capacity())`
atoms, including when used inside `cpu::PimXlDipole`. If the local atom
count will exceed that limit, start a new run with the larger Frame so
the driver rebuilds the workspace.

```cpp
cpu::PimXlDipole xl(/*cutoff [Å]=*/10.0,
                    /*alpha_by_type=*/{0.0, 1.0, 1.5},
                    /*xl_order=*/5);         // Niklasson K ∈ [3, 9]
xl.solver().set_convergence(1e-12);  // [e·Å]
xl.solver().set_max_iter(200);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{10.0, 0.5});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0005});
sim.set_evaluator_ref(xl);             // permanent q–q Coulomb added separately
sim.build();
sim.run(frame, 150);

xl.last_pol_energy();    // E_pol [eV] (also on frame.meta.get(kEnergy))
xl.last_pol_iters();     // SCC iterations — small once warm
xl.last_warm();          // false only on the first launch / after reset()
xl.last_aux_error();     // max|μ_aux − μ_scc| [e·Å] — distance to BO surface
xl.last_mu();            // converged dipoles, packed xyz [e·Å]
```

The dynamics check runs `PimXlDipole` and a cold-SCF `PimInducedDipole` with
the same parameters on identical trajectories and compares them step by step.

### Validation

**Gate A — stationary two-site fixed point, MetalWalls c8ad175d
(no Thole damping).** Geometry of
[`pim-induced-dipole-bulk`](#pim-induced-dipole-bulk) (q = ±1 e,
α = 1.0/1.5 Å³, r = 3 Å, L = 50 Å), driven by `cpu::md::MD` with
`VelocityVerlet{0.0}` so the auxiliary state persists between launches:

| Quantity | MetalWalls pin | Tol | Notes |
| -------- | -------------: | --- | ----- |
| \(E_{\mathrm{pol}}\) [eV] | **−2.4397739572766e-01** (−8.9660039191731e-3 Ha) | 1e-7 rel | cold **and** warm launches |
| \(F_{A,x} = -F_{B,x}\) [eV/Å] | **+3.4926913376021e-01** | 1e-7 rel | cold and warm |
| warm SCC iterations | < cold, and ≤ 2 | exact | `last_warm()` flagged |
| warm aux deviation [e·Å] | < 1e-10 | — | `last_aux_error()`, 0 at a fixed point |

The Thole two-site values of `pim-induced-dipole-bulk` Gate B
(\(E_{\mathrm{pol}} = -0.120409468148179\) eV,
\(F_{A,x} = 0.040341074209072\) eV/Å at `thole_a = 0.39`) are the same
fixed point under damping.

**Gate B — dynamics** (8-ion perturbed 2×2×2 rocksalt-parity toy, L = 20 Å,
150 × 0.5 fs velocity Verlet from rest, cutoff 10 Å, SCC tol 1e-12 in both
twins, shared `thole_a = 0.39`; \(E_{tot} = \mathrm{KE} + E_{\mathrm{pol}}\)
[eV]):

| Gate | Bound | Notes |
| ---- | ----- | ----- |
| \(\max_t \max_i \lVert\mu^{XL}_i(t) - \mu^{SCF}_i(t)\rVert\) | < 1e-6 e·Å | XL tracks the BO dipole surface |
| total warm SCC iterations | < cold-twin total (strict) | the point of iEL/SCF |
| \(\lvert E_{tot}(t_{end}) - E_{tot}(0)\rvert\), XL twin | < 5e-6 eV | no secular pumping |
| \(\lvert E_{tot}(t_{end}) - E_{tot}(0)\rvert\), SCF twin | < 5e-6 eV | control |

Both twins start from the identical state
(\(\lvert E_0^{XL} - E_0^{SCF}\rvert < 10^{-10}\) eV).

### Limitations

- **Guess dynamics only.** Forces/energy are always SCC-converged
  Hellmann–Feynman; there is no truncated-SCC ("SCF-less") iEL/0-SCF mode.
- **Not MaZe.** MetalWalls' mass-zero SHAKE-constrained dipole propagation is
  not implemented (the MaZe route exists for electrode charges:
  [`maze-symplectic-charge-dynamics`](#maze-symplectic-charge-dynamics)).

### References

- Albaugh, Demerdash & Head-Gordon, *J. Chem. Phys.* **143**, 174104 (2015) — iEL/SCF
- Niklasson et al., *J. Chem. Phys.* **130**, 214109 (2009), Table I — dissipative recursion coefficients
- Niklasson, *Phys. Rev. Lett.* **100**, 123004 (2008) — time-reversible XL
- Coretti, Bonella & Ciccotti, *J. Chem. Phys.* **149**, 191102 (2018) — MaZe for polarizable models (MetalWalls' route)

## qeq-fluctuating-charge — QEq fluctuating-charge equilibration {#qeq-fluctuating-charge}

### Summary

Charge equilibration (electronegativity equalization, Rappé & Goddard 1991):
per-atom fluctuating charges minimize a second-order charge energy with
per-type electronegativity \(\chi\) [eV] and hardness \(\eta\) [eV/e²] under a
total-charge constraint. Unlike the constant-potential electrode family
(`ConstPotBO` / `ConstPotCG` / `ConstPotMaZe`, fixed-Ψ Gaussian electrode
charges), QEq equilibrates **every parameterized atom** against its own
electronegativity. `cpu::md::QEq` binds at `md::Phase::pre_force` (order −50,
the slot of the electrode solvers) and writes `kAtom_charge` before the pair /
k-space forces run, so downstream Coulomb styles see equilibrated charges every
step. The check compares per-atom charges, the QEq objective and the downstream
Coulomb energy with LAMMPS `fix qeq/point`.

### Method

Rappé & Goddard (1991):

\[
E(q)=\sum_i\Bigl(\chi_i q_i+\tfrac12\eta_i q_i^2\Bigr)
 +\sum_{i<j,\;r_{ij}\le r_c}k_C\,\frac{q_i q_j}{r_{ij}},
\qquad \sum_i q_i = q_{\mathrm{tot}}
\]

\(k_C\) is the Coulomb constant of the run units: 14.3996454784879 eV·Å/e² in
`metal`, 1 in `lj`. **LAMMPS `fix qeq/point` uses a bare \(1/r\) coupling
instead**, also in its `metal` units. To use LAMMPS `qeq/point` parameters, solve in
`lj` units, where \(k_C=1\) and the numbers keep their Å, e and eV meaning. In
`metal` units the hardness \(\eta\) must be large enough for the
matrix with \(k_C/r\) to be positive definite; otherwise the solve throws.
The parameters below fail this test.

Stationarity gives

\[
(\eta_i\delta_{ij}+J_{ij})\,q=-\chi+\lambda\mathbf 1,\qquad J_{ij}=k_C/r_{ij},
\]

solved with two right-hand sides: \(Hs=-\chi\),
\(Ht=-\mathbf 1\), \(q=s-((\Sigma s-q_{\mathrm{tot}})/\Sigma t)\,t\) — so
\(\Sigma q = q_{\mathrm{tot}}\) holds exactly. With a neighbor list that covers
the cutoff and a box wider than twice the cutoff, Atomiverse solves both by
Jacobi-preconditioned conjugate gradient on the pairs; otherwise it factors the
dense matrix (Cholesky). Distances use the box minimum image and are refreshed
every launch, so charges follow the moving geometry.

Formaldehyde-like 4-atom cluster, LAMMPS `boundary f f f`, 40 Å cube,
`units metal`:

| id | type | element | x [Å] | y [Å] | z [Å] |
| -- | ---- | ------- | ----- | ----- | ----- |
| 1 | 1 | C | 20.0 | 20.0 | 20.0 |
| 2 | 2 | O | 20.0 | 20.0 | 21.205 |
| 3 | 3 | H | 20.943 | 20.0 | 19.412 |
| 4 | 3 | H | 19.057 | 20.0 | 19.412 |

| type | χ [eV] | η [eV/e²] |
| ---- | -----: | --------: |
| 1 (C) | 5.343 | 10.126 |
| 2 (O) | 8.741 | 13.364 |
| 3 (H) | 4.528 | 13.8904 |

LAMMPS command: `fix q all qeq/point 1 10.0 1.0e-10 500 param.qeq` with
`pair_style coul/cut 10.0`, `run 0` (setup equilibrates charges before output).

**Out of scope:** shielded / Slater kernels (`qeq/shielded`, `qeq/slater`,
`qeq/dynamic`); Ewald-summed QEq.

### Usage

```cpp
cpu::Frame frame(4);                   // H2CO toy: fill x/y/z, type, charge=0
frame.box = cpu::Box::cubic(40.0);

cpu::md::QEq qeq(/*cutoff [Å]=*/10.0);
qeq.set_type(/*type=*/1, /*chi [eV]=*/5.343, /*eta [eV/e²]=*/10.126); // C
qeq.set_type(2, 8.741, 13.364);                                      // O
qeq.set_type(3, 4.528, 13.8904);                                     // H
qeq.set_total_charge(0.0);  // [e], the default

cpu::md::MD sim;
sim.set_units("lj");             // k_C = 1: the LAMMPS qeq/point coupling
sim.set_neighbor(cpu::NeighborList<>{10.0, 0.5});
sim.set_evaluator(cpu::PairCoulCut{/*cutoff [Å]=*/10.0});  // sees equilibrated q
sim.set_integrator(cpu::md::VelocityVerlet{0.0});
sim.set_observer_ref(qeq);       // pre_force −50
sim.build();
sim.run(frame, /*nsteps=*/1);   // charges re-equilibrated every step

const auto& q = qeq.charges();   // [e], frame-row order (also on kAtom_charge)
const double e_qeq = qeq.qeq_energy();   // [eV] with these parameters
const double net = qeq.net_charge();     // [e], equals qtot exactly
```

Every atom type in the frame must be registered via `set_type` —
`build()` throws on an unparameterized type or without a neighbor
list that covers the cutoff; `cutoff ≤ 0` and `eta ≤ 0` throw.
For one solve at a fixed geometry without MD, call `qeq.run(frame, "lj")`.
For two atoms the closed form is
\(q=(\chi_2-\chi_1)/(\eta_1+\eta_2-2k_C/r)\).

### Validation (reference: LAMMPS)

LAMMPS 30 Mar 2026 - Development, QEQ package; Atomiverse in `lj` units.

| Quantity | Atomiverse | LAMMPS pin | Tol | Notes |
| -------- | --------------: | ---------: | --- | ----- |
| \(q(\mathrm C)\) [e] | `charges()[0]` | **+0.046279970820** | abs ≤ **1e-6** | |
| \(q(\mathrm O)\) [e] | `charges()[1]` | **−0.230795571743** | abs ≤ **1e-6** | |
| \(q(\mathrm H)\) ×2 [e] | `charges()[2..3]` | **+0.092257800461** | abs ≤ **1e-6** | symmetric H pair |
| \(\Sigma q\) [e] | two-vector constraint | **0** | abs ≤ **1e-12** | exact by construction |
| \(E_{\mathrm{QEq}}\) [eV] | `qeq_energy()` | **−0.467311783767** | abs ≤ **1e-6** | derived from the charges |
| \(E_{\mathrm{coul}}\) (`coul/cut`) [eV] | `PairCoulCut` × 14.399645 | **−0.254699311955** | abs ≤ **1e-6** | LAMMPS thermo `ecoul`; the `lj` run gives −0.0176878883 |

### Performance

1000 repeated `fix qeq/point` solves (dt = 0) vs 1000 `QEq` equilibrations with
the dense solver on the same geometry, one thread.

| Twin | \(T_{\mathrm{LAMMPS}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(T_{\mathrm{ATV}}/T_{\mathrm{LAMMPS}}\) |
| ---- | --------------------------: | -----------------------: | -------------------------------------------: |
| 1000 QEq solves, H₂CO N=4 | 0.000610 | 0.000275 | **0.45** |

Both times are below 1 ms; do not extrapolate the ratio to larger N.

### Limitations

- **Dense Cholesky**, \(O(N^3)\), when the box is not wider than twice the cutoff
  or no neighbor list covers the cutoff.
- **Point kernel only.**
- **Primary-image minimum-image coupling**; no Ewald-summed QEq.

### References

- A. K. Rappé, W. A. Goddard III, *J. Phys. Chem.* **95**, 3358 (1991), DOI [10.1021/j100161a070](https://doi.org/10.1021/j100161a070)
- LAMMPS `fix qeq/point`: <https://docs.lammps.org/fix_qeq.html>
- Related electrode family: [`const-pot-bo-parallel-plate`](md-constant-potential.md#const-pot-bo-parallel-plate)

## maze-symplectic-charge-dynamics — Mass-zero constrained (MaZe) electrode charge dynamics {#maze-symplectic-charge-dynamics}

### Summary

MaZe evolves constant-potential electrode charges as auxiliary degrees of
freedom with zero mass, constrained every step to the constant-potential
condition — the SHAKE-like formulation of Coretti, Scalfi, Bacon, Rotenberg,
Vuilleumier, Salanne, Ciccotti, Bonella (2020). `cpu::md::ConstPotMaZe`
(`set_symplectic` (default `true`), `set_convergence(tol)` [V], `set_max_iter`;
accessors `constraint_residual()`, `last_maze_iters()`, `max_dQ()`, `solver()`)
runs the symplectic mass-zero dynamics:

- Verlet extrapolation \(\tilde Q = 2Q_n - Q_{n-1}\) gives the time-reversible
  initial state;
- SHAKE corrections along the constraint gradients
  (\(Q_{n+1} = \tilde Q + A\gamma\), CG on \(A^2\gamma = -\sigma(\tilde Q)\))
  drive the constraint \(\sigma_i = (AQ - (\Psi - b))_i - \chi\) to `tol`
  every step (\(\chi\) = uniform potential shift of the simultaneous
  electroneutrality constraint, along the cached \(u = A^{-1}\mathbf 1\));
- the CG residual of the SHAKE system **is** the constraint violation, so the
  stopping rule bounds \(\lVert\sigma\rVert_\infty\) directly.

Solved tightly, the electrode charges are a function of the ionic positions
only: NVE ionic dynamics is time-reversible and the grand energy
\(KE + U - \sum_i\Psi_iQ_i\) shows no secular drift. `set_symplectic(false)`
selects the CG + Kolafa ASPC adiabatic path on `ConstPotBO` (the
loose run below). `max_iter` is a hard cap — the constraint CG throws
if exceeded.

### Method

For the linear constant-potential constraint the SHAKE iteration reduces to a
linear solve driven to near machine precision (Coretti 2020 §II.C), giving
three algorithmic invariants:

1. **Constraint at solver precision every step:**
   \(\lVert AQ-(\Psi-b)-\chi\mathbf 1\rVert_\infty \le\) `tol`.
2. **Time reversibility** (§II.B, §III): an NVE velocity-flip palindrome
   retraces the ionic trajectory, unlike dissipative predictor / loose-SCF
   adiabatic propagation.
3. **No secular drift** of \(E = KE + U - \sum_i \Psi_i Q_i\) (MetalWalls
   eq. 6), while a loose-tolerance adiabatic twin drifts (Fig. 2 discussion).

The converged charges themselves (MaZe = dense BO solution of the same KKT
system) equal those of the dense
[`ConstPotBO`](md-constant-potential.md#const-pot-bo-parallel-plate) solve.

**System.** Parallel-plate capacitor as an isolated 10-atom cluster in an
orthorhombic 30 × 30 × 40 Å cell, `PairGaussianCoul` cutoff 14 Å (> 12.73 Å
cluster diameter, < half of every cell edge, so every pair interacts exactly
once — the minimum-image model `ConstPotBO`'s elastance uses with
`xy_image_range()` 0, the default):

| Region | type | N | z [Å] | η [1/Å] | Ψ [V] | mass [amu] |
| ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottom plate | 1 | 4 | 4 | 2.0 | 0.0 | static |
| Top plate | 2 | 4 | 16 | 2.0 | +1.0 | static |
| Ion + | 3 | 1 | 8.5 | point | — | 40.0 |
| Ion − | 3 | 1 | 11.5 | point | — | 40.0 |

Plate sites at xy ∈ {1.5, 4.5}²; ions ±0.5 e at (2.1, 2.1, 8.5) and
(4.2, 4.2, 11.5) Å (lateral separation 2.97 Å), zero initial velocity. NVE
velocity Verlet, dt = 0.25 fs, 400 steps forward, velocity flip, 400 steps back
(palindrome); grand-energy drift sampled after a 5-step settle. The dissipative
contrast is the identical trajectory with `set_symplectic(false)`, a CG tolerance of 1e-3
and ASPC order 2. MetalWalls' twins were also run on the periodic
6 × 6 × 20 Å cell this cluster was cut from (maximum min-image distance
10.9 Å); a 12 Å cutoff there would count up to two images per direction while
the elastance counts one, so that cell is not used for the dynamics.

### Usage

```cpp
cpu::md::ConstPotMaZe maze(/*eta [1/Å]=*/2.0);
maze.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
maze.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
maze.set_convergence(1e-10);    // ‖σ‖∞ constraint tolerance [V]
// maze.set_symplectic(false);  // CG+ASPC adiabatic path

std::vector<double> etas = {0.0, 2.0, 2.0, 0.0};   // walls Gaussian, ions point
cpu::PairGaussianCoul pg(/*cutoff=*/14.0, etas, /*include_self=*/true);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{14.0, 0.5});
sim.set_evaluator_ref(pg);
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.00025});
sim.set_observer_ref(maze);     // pre_force −50
sim.set_observer(cpu::md::FixFreeze{1});
sim.set_observer(cpu::md::FixFreeze{2});
sim.build();
sim.run(frame, 400);
maze.constraint_residual();     // ≤ maze.tol() [V]
maze.last_maze_iters();         // 0 when the Verlet guess already satisfies σ
maze.max_dQ();                  // max |Q_i(t) − Q_i(t−1)| [e]
```

MD sorts rows spatially, so find the ions by tag. The
underlying BO machinery (electrode registration, eta, images, neutrality,
CG tolerance, predictor) is reached through `solver()`.

### Validation (reference: MetalWalls c8ad175d + Coretti 2020 invariants)

Theory: Coretti et al. 2020, DOI 10.1063/5.0007192; MetalWalls JOSS 2020.

**External pin — dilute-limit electrode charge.** The same 10-atom cluster in a
200 Å cell (cutoff 60 Å) against MetalWalls' Ewald on the identical cluster:

| MW cell L [Å] | MW Q_top [e] | rel Δ vs ATV |
| ---: | ---: | ---: |
| 40 | +0.1267873919608 | +6.301e-4 |
| 60 | +0.1267203095694 | +1.006e-4 |
| 100 | +0.1267091472474 | +1.255e-5 |
| **200** | **+0.1267076937357** | **+1.076e-6** |
| Atomiverse (isolated) | **+0.1267075573679** | — |

Pin: Q_top = +0.1267076937357 e, rel ≤ 1e-4 (MetalWalls' own image residual).
The grand energies agree to 7.473e-6 relative at L = 200 Å (MW −0.9831291093381
eV vs ATV −0.9831217623464 eV), 4e-7 after 1/L³ extrapolation.

**Invariants** (Release build):

| Quantity | Atomiverse (MaZe, measured) | MetalWalls (same invariant) | Tol | Notes |
| -------- | --------------------------: | --------------------------: | ---------- | ----- |
| Constraint residual \(\lVert\sigma\rVert_\infty\), every step [V] | **9.99e−11** (max) | 2.83e-16 | ≤ **1e−10** | CG stop rule bounds it directly |
| Electrode electroneutrality \(\lvert\sum Q\rvert\), every step [e] | **5.6e−17** (max) | exact | ≤ **1e−9** | χ shift along \(u=A^{-1}\mathbf 1\) |
| Palindrome ion-position return error [Å] | **1.4e−14** | 2.29e-7 | ≤ **1e−6** | 2 × 400 steps, velocity flip |
| Palindrome electrode-charge return error [e] | **9.0e−13** | 5.95e-10 | ≤ **1e−6** | vs first-solve charges |
| MaZe vs loose CG+ASPC twin, position return | 1.4e−14 vs **1.07e−05** | 2.29e-7 vs 1.07e-5 | ratio < **0.1** | reversible vs dissipative |
| NVE grand-energy drift (after 5-step settle) [eV] | **7.57e−08** | 6.76e-7 | ≤ **1e−6** | \(KE+U-\sum\Psi_iQ_i\) |
| MaZe drift vs loose (cg_tol 1e−3) twin drift [eV] | 7.57e−08 vs **1.76e−06** | — | MaZe < twin | 23× better conserving |
| \(Q_{\mathrm{top}}\) first solve, 6 × 6 × 20 Å twin [e] | **+0.135822** | +0.15296 (3D Ewald) | > 0 at ΔΨ = +1 V | twin agrees: +0.135821 |
| Min ion–ion separation [Å] | **3.798** | — | > **1.8** | scenario validity |

MetalWalls' palindrome figure is an upper bound (its text restart file carries
15 significant digits); its constraint holds with `maze inversion` in one exact
solve, and MaZe ≡ Born–Oppenheimer there to 1e-17 e per site.

### Limitations

- **Minimum-image elastance** on a small textbook cell; no electrode Ewald sum.
- **Two probe ions, NVE, static walls** — no electrolyte bath, thermostat or
  piston (see [`const-pot-il-edl-box`](md-constant-potential.md#const-pot-il-edl-box) and
  [`piston-electrode-pz`](md-constant-potential.md#piston-electrode-pz)).
- **Dense \(O(N_{\mathrm{elec}}^2)\) mat-vecs** in the constraint CG (\(A^2\gamma\)
  via two applications of \(A\)); large-electrode scaling:
  [`const-pot-cg-large-electrode`](md-constant-potential.md#const-pot-cg-large-electrode).
- The CG+ASPC adiabatic path (`set_symplectic(false)`) is documented under
  [`electrode-charge-predictor`](md-constant-potential.md#electrode-charge-predictor).

### References

- Coretti, Scalfi, Bacon, Rotenberg, Vuilleumier, Salanne, Ciccotti, Bonella, *Mass-zero constrained molecular dynamics for electrode charges in simulations of electrochemical systems*, *J. Chem. Phys.* **152**, 194701 (2020), DOI [10.1063/5.0007192](https://doi.org/10.1063/5.0007192)
