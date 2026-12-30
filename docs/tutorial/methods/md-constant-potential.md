# Constant-potential electrodes

**Constant-potential** (Born–Oppenheimer) electrode electrostatics: metal atom
groups are held at fixed applied potentials \(\Psi\), and every step the
electrode site charges \(Q\) are solved from a Gaussian elastance matrix so each
electrode atom sits at its target potential in the field of the electrolyte and
of the other electrode charges. This is the classical electrochemical MD model
of MetalWalls and of the LAMMPS ELECTRODE package (`fix electrode/conp`).

Register each electrode type **once** with either `add_electrode` or
`add_electrode_charge`. Each type must occur in `kAtom_type` among the
Frame’s owned atoms. Build rejects missing types, duplicate registrations
and a type assigned both modes. All sites of the same type form one group.
A prescribed charge is the group total and takes precedence over neutrality.
Pass only applied-potential groups to `ChargingWork`.

Build fixes membership by `kAtom_tag`. Rows may reorder while the same sites
remain owned. With the one-argument constructor the solver reuses the original geometry. Call
`set_rebuild_matrix_every_step(true)` before building for moving walls or a
changing cell. This refreshes the numerical factors without changing groups.

Use `cuda::md::ConstPotBO` on one GPU with all atoms local, no ghosts and
populated `kAtom_type`, `kAtom_tag` and `kAtom_charge` columns. Each tag must
be unique. The CUDA solver uses dense FP64 Cholesky factors and reserves
the workspace at build time. See the [electrode roadmap](../../roadmap/electrodes.md)
for solver and predictor availability by backend.
After a row reorder, `charges()` remains in increasing tag order and the
Frame charge column follows the current rows.

The public surface is a set of **Components** on `cpu::md::MD`, never a Driver
category and never a charge solve inside `KSpace*`:

- `cpu::md::ConstPotBO` — dense (or conjugate-gradient, `set_solver`) BO solve, mounted with
  `sim.on(md::Phase::pre_force).add_ref(conp, -50)` so pair and k-space forces
  see the updated charges. Parameters are the constructor argument \(\eta\)
  [1/Å] and functions (`add_electrode(type, Psi[, eta])`,
  `set_neutrality`, `set_xy_image_range`, `set_rebuild_matrix_every_step`,
  `set_solver`, `set_convergence`, `set_max_iter`, `set_predictor`, …); results are
  `total_charge(e)` and `neutrality_residual()`, and solved charges land on
  `kAtom_charge` (electrolyte rows are never rewritten).
- `cpu::md::ConstPotCG` — Jacobi-PCG solve on the same elastance.
- `cpu::md::DipoleElectrodeJoint` — PIM dipoles and electrode charges solved
  jointly.
- Companions: `cpu::ElectrodeChargeObserver` (measures \(Q_e\)),
  `cpu::md::FixFreeze` (immobile walls), the piston and predictor members, and
  the `updates_owned_charges()` halo protocol.

The sections below use the CPU backend and need `-DATV_BUILD_MD=ON`, and
`-DATV_BUILD_KSPACE=ON` where they use PME. Constant-charge control
(`add_electrode_charge`)
is on [constant-charge electrodes](md-constant-charge.md#const-charge-electrode);
Thomas–Fermi metallicity (`set_thomas_fermi`) on
[Thomas–Fermi electrodes](md-thomas-fermi.md#thomas-fermi-electrode).

Record of the comparison with the reference program: [`regressions/md/constant-potential/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-potential).

## Physics

Siepmann–Sprik Gaussian electrode charges of width \(\eta\) [1/Å]. For
electrode atoms \(i,j\) the elastance (potential response) matrix elements are
(\(k_e\) is the run's Coulomb constant, 14.399645 eV·Å/e² in metal units):

\[
A_{ii} = k_e\,\eta\sqrt{\frac{2}{\pi}}
  + \sum_{(n_x,n_y)\neq(0,0)} k_e\,\frac{\operatorname{erf}\!\bigl((\eta/\sqrt{2})\,r_{n}\bigr)}{r_{n}},
\quad
A_{ij} = \sum_{n_x,n_y} k_e\,\frac{\operatorname{erf}\!\bigl(\eta_{ij}\,r_{ij,n}\bigr)}{r_{ij,n}}
\]

with \(\eta_{ij} = \eta_i\eta_j / \sqrt{\eta_i^2+\eta_j^2}\). The electrolyte
contribution to the potential on electrode site \(i\) is

\[
b_i = \sum_{j\notin\mathrm{elec}} \sum_{n_x,n_y}
  k_e\,q_j\,\frac{\operatorname{erf}(\eta\,r_{ij,n})}{r_{ij,n}}.
\]

The unconstrained BO solve is \(A Q = \Psi - b\). With **electroneutrality**
(the default, `ElectrodeNeutrality::Electrodes`; LAMMPS ELECTRODE `symm on`), charges are the
projection

\[
Q = \Bigl(A^{-1} - \frac{A^{-1}ee^{\mathsf T}A^{-1}}{e^{\mathsf T}A^{-1}e}\Bigr)(\Psi - b)
\]

so \(\sum_i Q_i = 0\). The default solver is a dense Cholesky factorization;
residual and group totals are diagnostics on the component.
With `bo.set_solver("cg")`, tightening `bo.set_convergence(tol)` between
runs refreshes the finite-cell constraint responses and their Schur
factor before the next velocity update, even on the same Frame.

## Finite xy image sum

With `ConstPotBO(eta)`, the default \(R=0\) uses the minimum image.
For an orthorhombic cell, `set_xy_image_range(R)` with \(R>0\) sums
\(-R\le n_x,n_y\le R\) in both \(A\) and \(b\), including each noncentral
self image once. There are \((2R+1)^2\) cells and no copies along z.
Read the current half-range from `bo.xy_image_range`. Negative values raise
`ValueError`. The four-argument Ewald solver below accepts only zero,
which leaves its periodic sum unchanged.

This example solves for two stationary plates at a bias of 1 V. The zero
field supplies an evaluator without adding an external force.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.from_lengths_tilts([6, 6, 40], [0, 0, 0])
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.zeros(2))
atoms.insert("x", np.array([3.0, 3.0]))
atoms.insert("y", np.array([3.0, 3.0]))
atoms.insert("z", np.array([18.0, 22.0]))
frame["atoms"] = atoms
atv.units.annotate(frame, "metal")

bo = atv.md.ConstPotBO(0.35)
bo.add_electrode(1, 0.0)
bo.add_electrode(2, 1.0, 0.65)
bo.set_xy_image_range(2)
sim = atv.md.MD(units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.1))
sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
sim.set_observer(bo)
sim.run(frame, 0)
print(bo.xy_image_range, bo.total_charge(1))  # 2, about 0.095714 e
```

For these two sites in vacuum, neutrality gives
\(Q_2=-Q_1=(\Psi_2-\Psi_1)/(A_{11}+A_{22}-2A_{12})\).
The printed charge is for 25 cells. To check convergence at fixed geometry,
change the range and run zero steps on the same Frame. The next run recomputes
the charges and forces before the first velocity update.

```python
bo.set_xy_image_range(1)
sim.run(frame, 0)
print(bo.xy_image_range, bo.total_charge(1))  # 1, about 0.110394 e
```

The neutral capacitor response converges only as
\(O(1/R)\), while the cost per site pair grows as \(O(R^2)\).

## Open-z Ewald cell

Use `ConstPotBO(eta, alpha, cutoff, accuracy)` for an orthorhombic
cell periodic in x and y. The solver reconstructs physical z from the
wrapped position and image counter. Changing the empty height has no
effect if the physical coordinates stay fixed.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.from_lengths_tilts([6, 7, 18], [0, 0, 0])
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2, 3], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 3], dtype=np.uint32))
atoms.insert("mass", np.array([197.0, 197.0, 23.0]))
atoms.insert("charge", np.array([0.0, 0.0, 0.3]))
atoms.insert("x", np.array([1.0, 1.0, 2.0]))
atoms.insert("y", np.array([2.0, 2.0, 3.0]))
atoms.insert("z", np.array([2.0, 6.0, 4.0]))
frame["atoms"] = atoms

bo = atv.md.ConstPotBO(eta=1.4, alpha=0.5, cutoff=10, accuracy=1e-20)
bo.add_electrode(1, -0.35)
bo.add_electrode(2, 0.6, 1.9)
bo.set_solver("cg")
bo.set_convergence(1e-13)
bo.set_max_iter(50)
bo.set_predictor(2)
bo.set_thomas_fermi(l_tf=0.5, site_volume=[12.0, 24.0, 0.0])  # last row is an ion
sim = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
sim.set_observer(bo)
sim.run(frame, 0)
print(frame["atoms"]["charge"], frame.meta["energy"])
print(bo.last_iters, bo.potential_offset, bo.constrained_residual)
sim.run(frame, 3)
assert bo.predictor_history_size == 3 and not bo.last_used_predictor
sim.run(frame, 1)
assert bo.last_used_predictor
print(bo.last_slab_guess, bo.last_iters)
```

Here eta and alpha are inverse Å. The real sum includes at least
`cutoff` Å and expands to cover the broadest Gaussian. The dimensionless
`accuracy` between zero and one controls the Gaussian tails in both sums.
Use a complete Frame and fixed planar lengths. Moving electrode sites
automatically refresh the matrix. Both solvers require applied potentials
(V) and global neutrality. Leave finite-image and partial-force options disabled.

Choose `"cholesky"` (default) to reuse a factorization on fixed plates,
or `"cg"` to avoid factoring the dense matrix. For \(m\) sites, first
share the compensating charge \(-\sum q_{\rm ion}\) equally as \(Q_0\).
A Householder reflection supplies an orthonormal basis \(Z\) for changes
with zero sum. Both methods solve

\[
(Z^T A Z)y = Z^T(\Psi + E_z z - b - A Q_0), \qquad Q=Q_0+Zy.
\]

The reduced matrix takes \(O(m^2)\) storage and work to form. A cold CG
solve starts at \(y=0\), giving \(Q_0\) in physical coordinates. With
[ASPC](#electrode-charge-predictor) enabled, the solver extrapolates the
last \(K+1\) physical charge vectors in ascending atom tag order. For the
result \(u\) and current target \(T=-\sum q_{\rm ion}\), it starts at

\[
g = u + \mathbf 1 (T-\mathbf 1^Tu)/m,\qquad y_0=Z^T(g-Q_0).
\]

The uniform shift gives the closest charge vector with sum \(T\).
Prediction and projection cost \(O((K+1)m)\) using the same reflection.
Read `bo.last_slab_guess` for a copy of \(g\) in e, ordered by tag.
`bo.total_charge(i)` follows electrode registration order. The guess is
empty when ASPC did not seed slab CG, including Cholesky, a single site
and an exactly zero reduced right-hand side.

CG costs \(O(m^2)\) per iteration. The relative residual
tolerance (`bo.tol`, default `1e-10`) applies to the reduced right-hand
side. The residual 2-norm must also be at most `1e-12` in run potential
units. When the recurrence meets both bounds, CG recomputes the residual
from the reduced matrix and the candidate solution. If either bound fails,
CG restarts from that residual with the remaining iterations.
The solver checks the net charge and maximum potential error
after removing the common shift independently, each to `1e-12`.
Breakdown or exhaustion of `bo.max_iter` (default 500) raises
`RuntimeError` before charges are written. `bo.last_iters` remains
readable after driver release and is zero for Cholesky or a single site.

The example uses [Thomas–Fermi screening](md-thomas-fermi.md) with a
length of 0.5 Å. To use one density instead, replace the volume call with
`bo.set_thomas_fermi(l_tf=0.5, site_density=1/16)` [1/Å³].
Omit the call or set the length to zero for a perfect metal.

The slab already supplies **all** Coulomb forces, virials and energy U,
including ion images, self corrections and the screening energy. Do not attach another Coulomb
or Ewald evaluator. To obtain the fixed-voltage energy Ω, subtract
the sum of applied voltages times group charges in metal units, or use
`ChargingWork` once. The one-argument constructor keeps its original
charge-update behavior.

### Normal electric field

For a uniform field along z, pass the same field to two components.
Call `bo.set_field` before attaching the solver so the charge response
includes the field. Register one `FixEfield` for the applied force
\(q_i E_z\) and work \(-E_z\sum_i q_i z_i\) on **all** sites and ions.
The slab requires \(E_x=E_y=0\). In metal units the field is in V/Å,
the electrode potentials are in V and the energy is in eV.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.from_lengths_tilts([2, 2, 20], [0, 0, 0])
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2, 3], dtype=np.uint32))
atoms.insert("mass", np.array([197.0, 197.0, 23.0]))
atoms.insert("charge", np.array([0.0, 0.0, 0.125]))
atoms.insert("x", np.ones(3))
atoms.insert("y", np.ones(3))
atoms.insert("z", np.array([7.0, 13.0, 10.0]))
frame["atoms"] = atoms
atv.units.annotate(frame, "metal")

field = (0.0, 0.0, 0.125)
bo = atv.md.ConstPotBO(eta=0.2, alpha=0.4, cutoff=9, accuracy=1e-20)
bo.add_electrode(1, 0.0)
bo.add_electrode(2, 0.0)
bo.set_field(*field)
sim = atv.md.MD(dt=0.001, units="metal").set_observer(bo)
sim.set_evaluator(atv.md.FixEfield(*field))
sim.run(frame, 0)
print(frame["atoms"]["charge"])  # about [-0.068947, -0.056053, 0.125] e
print(bo.potential_offset, bo.constrained_residual)
```

The applied field contributes no virial through `FixEfield`.
The gauge is the finite part of Parry’s zero mode, without a background.
In ascending site-tag order, reshape `bo.last_matrix` to a square matrix
\(A\) in eV/e². The ionic potentials \(b\) in `bo.ion_potentials` exclude
the applied field. Each site satisfies

\[
(AQ)_i + b_i - \Psi_i - E_z z_i = \lambda .
\]

Here \(z_i\) is unwrapped and \(\lambda\) is `bo.potential_offset` in V.
Translating the neutral cell by \(h\) shifts \(\lambda\) by \(-E_z h\)
and preserves the charges, work and forces. The solver centers the heights
on the first site before projection and restores this common shift for
reporting. The raw `solve_residual` includes the shift, while
`constrained_residual` removes it. At fixed total charge, the implicit
charge response contributes \(\lambda\sum_i dQ_i=0\) to the energy
differential. This leaves the explicit field force above.
`ElastanceObserver` reports the spectral condition on neutral charge
variations (one for a single site). `matrix_condition` remains the
diagonal diagnostic.

## References of the numbers

- **LAMMPS** ELECTRODE package for the BO plate, from its shipped logs, and
  core LAMMPS for charge sums and `fix setforce 0`.
- **MetalWalls** release 20.05, git `c8ad175d`, for CG electrodes, ASPC,
  per-electrode \(\eta\), piston, PIM ⊕ electrode and EDL boxes. Pins are numbers
  the binary printed (`total_charges.out`, `charges.out`,
  `electrode_forces.out`).
- **Literature / analytic** where no binary applies (halo invariant, Gaussian
  kernels).

## Common limitations

- **Truncated real-space elastance** with the one-argument constructor:
  Gaussian kernels with direct 2D \(xy\) images. The
  [open-z Ewald cell](#open-z-ewald-cell) has no such truncation.
- **Fully periodic ATV box.** LAMMPS slabs use `boundary p p f`; ATV shifts
  \(z\) into \((0,L_z)\) so VelocityVerlet PBC does not wrap the slab.
- **Dense \(O(N_{\mathrm{elec}}^3)\) default solve** and
  \(O(N_{\mathrm{elec}}^2 R^2)\) matrix build; use CG and ASPC for larger walls.

## Mixed control

This C++ program sets type 1 to 0.6 V and fixes type 2 at −0.17 e.
Prescribed totals override neutrality. Only type 1 contributes to charging
work. The Gaussian pair evaluator supplies forces, so leave
`set_write_electrode_forces` off to avoid counting electrode–ion forces twice.
The zero-step run evaluates the initial geometry.

```cpp
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/electrodes/charging_work.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_mass)[i] = i == 2 ? 35 : 197;
        f.span(kAtom_charge)[i] = i == 2 ? 0.25 : 0;
        f.span(kAtom_x)[i] = i == 2 ? 11 : 10;
        f.span(kAtom_y)[i] = i == 2 ? 11.5 : 10;
        f.span(kAtom_z)[i] = i == 2 ? 11.25 : 10 + 4 * i;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    cpu::md::ConstPotBO bo(1.4);
    bo.add_electrode(1, 0.6, 0.8);
    bo.add_electrode_charge(2, -0.17);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_integrator(cpu::md::VelocityVerlet{0.001});
    sim.on(md::Phase::pre_force).add_ref(bo, -50);
    sim.set_neighbor(cpu::NeighborList<>{6.0, 0.5});
    sim.set_evaluator(cpu::PairGaussianCoul{6.0, {0, 0.8, 1.4, 0}, true});
    sim.set_evaluator(cpu::electrodes::ChargingWork{{1}, {0.6}});
    sim.build();
    sim.run(f, 0);
    std::cout << bo.electrode_potential(1) << " V" << std::endl;
}
```

See the [electrode roadmap](../../roadmap/electrodes.md) for backend
coverage. The program
[`md/constant-potential/const-pot-bo-constrained.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constant-potential/const-pot-bo-constrained.cpp) shows both
namespace choices and checks the resulting charges and energy.

## References

- Ahrens-Iwers, Janssen, Tee, Meißner, *J. Chem. Phys.* **157**, 084801 (2022),
  DOI [10.1063/5.0099239](https://doi.org/10.1063/5.0099239) — LAMMPS ELECTRODE.
- Marin-Laflèche et al., MetalWalls, *J. Open Source Softw.* **5**, 2373 (2020),
  DOI [10.21105/joss.02373](https://doi.org/10.21105/joss.02373).
- Scalfi, Dufils, Reeves, Rotenberg, Salanne, *J. Chem. Phys.* **153**, 174704
  (2020), DOI [10.1063/5.0028232](https://doi.org/10.1063/5.0028232).
- J. I. Siepmann, M. Sprik, *J. Chem. Phys.* **102**, 511 (1995) — Gaussian
  fluctuating electrode charges at fixed potential.
- S. K. Reed, O. J. Lanning, P. A. Madden, *J. Chem. Phys.* **126**, 084704
  (2007) — constant-potential MD electrodes.
- L. Scalfi *et al.*, *Chem. Rev.* **122**, 10899 (2022) — constant-potential
  and electrochemical MD review.

## const-pot-bo-parallel-plate — BO solve, parallel-plate madelung twin {#const-pot-bo-parallel-plate}

The LAMMPS ELECTRODE **madelung** four-atom parallel-plate twin on
`ConstPotBO`. Asserts electroneutrality, charge sign, and
\(\lvert Q_{\mathrm{top}} - Q_{\mathrm{pin}}\rvert / \lvert Q_{\mathrm{pin}}\rvert
\le 1\%\) (2D-image Gaussian \(A\) vs full `ewald/electrode`), both standalone
and with the component bound on MD.

### System

| Item | Setting |
| ---- | ------- |
| Geometry | 4 atoms: bot/top electrode (types 1,2), electrolyte \(\pm 0.5\,e\) (type 3) |
| Relative \(z\) [Å] | electrode \(\{-2,+2\}\), electrolyte \(\{-1,+1\}\); shifted into \((0,L_z)\) as \(z=\{8,12,9,11\}\) |
| Box | \(L_x=L_y=1\) Å, \(L_z=20\) Å, orthorhombic, fully periodic ATV box |
| Applied \(\Psi\) | \(\Psi_{\mathrm{bot}}=0\) V, \(\Psi_{\mathrm{top}}=1\) V (\(\Delta\Psi=1\) V) |
| Gaussian width | \(\eta = 2.0\) Å⁻¹ |
| Neutrality | on (`symm`) |
| Image range | 250 cells |

### Code

Select `metal` units so the box lengths are in Å, charges in e and potentials
in volts. The default Lennard-Jones units are reduced. In metal units,
0.1 fs is 0.0001 ps.

```cpp
cpu::Frame frame(4);
const double z[4]  = {8.0, 12.0, 9.0, 11.0};
const double q0[4] = {0.0, 0.0, 0.5, -0.5};
const int typ[4]   = {1, 2, 3, 3};
for (int i = 0; i < 4; ++i) {
    frame.span(kAtom_z)[i] = z[i];           // x = y = 0
    frame.span(kAtom_charge)[i] = q0[i];
    frame.span(kAtom_type)[i] = typ[i];
    frame.span(kAtom_mass)[i] = (typ[i] < 3) ? 196.966553 : 1.0;
    frame.span(kAtom_tag)[i] = i + 1;
}
frame.box = cpu::Box::orthorhombic(1.0, 1.0, 20.0);

cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
conp.set_xy_image_range(250);
conp.set_rebuild_matrix_every_step(true);  // optional if geometry moves

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/12.0, /*skin=*/0.5});
sim.set_evaluator(cpu::PairCoulCut{/*cutoff=*/12.0});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0001});
sim.on(md::Phase::pre_force).add_ref(conp, -50);   // default binding: pre_force @ -50
sim.build();
sim.run(frame, /*nsteps=*/1);

const double q_bot = conp.total_charge(0);  // [e]
const double q_top = conp.total_charge(1);  // [e]
```

### Reference

LAMMPS **3 Nov 2022**, ELECTRODE package example
`examples/PACKAGES/electrode/madelung` (`in.ewald-ew3dc`, `plate_cap.py`), log
`log.1Dec2022.madelung-ewald-ew3dc.g++.1` after `run 0` with
`fix electrode/conp 0 2 couple top 1 symm on`,
`kspace_style ewald/electrode 1e-8`, `kspace_modify slab 8.0`.

### Accuracy

| Quantity | Atomiverse check / pin | LAMMPS pin | Tol | Notes |
| -------- | --------------------: | ---------: | --- | ----- |
| \(Q_{\mathrm{top}}\) [e] | within **1%** of pin | **+0.279214485147238** | rel ≤ **0.01** | 2D-image \(A\) vs full Ewald electrode |
| \(Q_{\mathrm{bot}}\) [e] | opposite of top under neutrality | **−0.279214485147238** | — | sign checked |
| \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-10}\) | ~0 (`symm on`) | **1e-10** | electroneutrality residual |
| \(\mathrm{sign}(Q_{\mathrm{top}})\) | \(+1\) at \(\Delta\Psi=+1\) V | \(+\) | exact | capacitive polarity |
| Electrolyte \(q\) | unchanged \(\{+0.5,-0.5\}\) | fixed | exact write-back | only electrode rows rewritten |
| PE (kcal/mol, real units) | **not compared** | 139.943964815502 | — | unit system differs |

**Literature cross-check (not the pin):** the pure real-space 2D Gaussian
lattice sum `plate_cap.py` in the same LAMMPS example directory (metal units,
image range ≳ 200) gives \(Q_{\mathrm{top}}^{\mathrm{Madelung}} \approx
+0.27941\,e\) — relative difference vs the Ewald-electrode log pin ≈ **0.07%**.
The 1% tolerance therefore covers the missing reciprocal electrode matrix.

## const-pot-cg-large-electrode — CG solve, multi-site plate {#const-pot-cg-large-electrode}

`cpu::md::ConstPotCG` solves the same \(A Q = \Psi - b\) (plus neutrality
projector) with **Jacobi-preconditioned conjugate gradient**
(`set_convergence`, `set_max_iter`) instead of a dense
inverse; it keeps the dense row-major \(A\). Same physics matrix → CG and BO
site charges must agree to machine-relevant tolerances. The section pins a
primary-cell \(Q_{\mathrm{top}}\) against MetalWalls and checks CG ≡ dense BO
on a \(4\times 4\) planar capacitor per wall (\(N_{\mathrm{elec}}=32\)) sharing
\(A\), \(\eta\), \(\Psi\) and the projector.

### System

| Item | Setting |
| ---- | ------- |
| Geometry (large) | Bottom/top walls: \(4\times 4\) grids at \(z=\{8,12\}\) Å; electrolyte \(\pm 0.5\,e\) at box-center \(xy\), \(z=\{9,11\}\) Å |
| \(N_{\mathrm{elec}}\) | **32** (16 + 16) |
| Box | \(L_x=L_y=4\) Å, \(L_z=20\) Å, orthorhombic, fully periodic ATV |
| Applied \(\Psi\) | \(\Psi_{\mathrm{bot}}=0\) V, \(\Psi_{\mathrm{top}}=1\) V |
| Gaussian width | \(\eta = 2.0\) Å⁻¹ |
| Neutrality | on (`symm`) |
| Image range | 0, the default |
| CG controls | `tol` 1e-14 (standalone twin), `max_iter` 2000 |

The pinned number comes from the primary-cell system: the 2-electrode madelung
geometry (4 particles on one \((x,y)\) line, cell \(1\times1\times20\) Å) at
image range 0, where min-image is exactly the isolated cluster.

### Code

```cpp
cpu::md::ConstPotCG cg(/*eta [1/Å]=*/2.0);
cg.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
cg.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
cg.set_convergence(1e-14);
cg.set_max_iter(2000);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/12.0, /*skin=*/0.5});
sim.set_evaluator(cpu::PairCoulCut{/*cutoff=*/12.0});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0001});
sim.set_observer_ref(cg);
sim.build();
sim.run(frame, /*nsteps=*/1);

const double q_top = cg.total_charge(1);  // [e]
const int iters = cg.cg_iterations();
// A cpu::md::ConstPotBO bo(2.0) with the same electrodes on a second Frame
// gives the same site charges to 1e-8 e.
```

### Reference

**MetalWalls** `c8ad175d` (`num_pbc 2`, `num_steps 0`,
`electrode_charges cg 1.0e-14 2000`, `charge_neutrality true electrodes`,
`coulomb_rtol/ktol 1.0e-12`). MetalWalls has no non-periodic mode, so the twin
takes \(L_x=L_y=L\to\infty\) and \(L_z\to\infty\) (its 2D scheme discretizes
the \(k_z\) integral at spacing \(2\pi/L_z\)). At \(L = L_z = 1600\) Å
MetalWalls prints \(Q_{\mathrm{top}} = 0.2717535546806\) e; the lateral
\(1/L^3\) convergence extrapolates to
\(Q_{\mathrm{top}}^{\mathrm{MW}}(\text{isolated}) = 0.2717535549687\) e.
ATV prints 0.271753554945 e (\(9\times10^{-11}\) relative).

### Accuracy

| Quantity | Atomiverse check / pin | Twin / pin | Tol | Notes |
| -------- | --------------------: | ---------: | --- | ----- |
| \(\max_i \lvert Q_i^{\mathrm{CG}} - Q_i^{\mathrm{BO}}\rvert\) [e] | \(\le 10^{-8}\) | dense BO | **1e-8** | site-wise |
| \(\lvert Q_{\mathrm{group}}^{\mathrm{CG}} - Q_{\mathrm{group}}^{\mathrm{BO}}\rvert\) [e] | \(\le 10^{-8}\) | dense BO | **1e-8** | bot and top groups |
| \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-10}\) | ~0 (`symm`) | **1e-10** | electroneutrality residual |
| Primary \(Q_{\mathrm{top}}\) [e] | within **1e-6** of pin | **0.27175356** (MetalWalls) | abs \(\le\) **1e-6** | 2-elec madelung, image range 0 |
| Electrolyte \(q\) | unchanged \(\{+0.5,-0.5\}\) | fixed | exact write-back | only electrode rows rewritten |
| MD-bound \(Q_{\mathrm{top}}\) vs BO | \(\lvert\Delta\rvert \le 10^{-6}\) e | dense BO | **1e-6** | one VV step, `PairCoulCut` |

The large-plate numbers are a CG-vs-dense-BO equivalence on a shared truncated
\(A\), not a MetalWalls comparison: at image range 0 the plate sits
20.9% above MetalWalls' full 2D-Ewald answer (0.365146 vs 0.301964 e), and the
gap shrinks only as \(0.0260/R\).

### Performance

MetalWalls `c8ad175d` vs ATV on the same 32-site box, single rank,
`OMP_NUM_THREADS=1`, best of 5: ATV 0.01 s, MetalWalls 0.58 s, ratio 0.026.
MetalWalls' wall includes MPI start-up and Ewald k-tables and computes the
converged 2D-Ewald elastance, while ATV computes only the min-image truncation
(32-site CG solve 0.032 ms, dense BO 0.203 ms); it is not an algorithmic win.

### Limitations

- **Primary-cell elastance for the large plate** — a multi-site correctness
  check, not 2D-image / electrode-Ewald parity with production cells.
- **Dense \(A\) storage.** Jacobi-PCG still builds a dense
  \(N_{\mathrm{elec}}\times N_{\mathrm{elec}}\) matrix; matrix-free / sparse /
  Ewald-electrode products for very large walls are not available.
- **No ASPC warm-start on `ConstPotCG`** — the predictor is the BO conjugate-gradient
  path ([`electrode-charge-predictor`](#electrode-charge-predictor)).

## const-pot-charge-halo-mpi — Post-solve ghost-charge refresh {#const-pot-charge-halo-mpi}

Constant-potential MD rewrites electrode charges **mid-step**: the Q solve runs
at `md::Phase::pre_force`, *after* the step's forward halo has populated ghost
atoms. Without a second, post-solve charge communication, the force stages read
ghost charges that are **one solve stale** — and identically **zero on the
first step**, since electrode charges start at 0. Forces are then silently
wrong across every periodic face and rank cut.

Any Component that declares `updates_owned_charges()` (`ConstPotBO`,
`ConstPotCG`, `ConstPotMaZe`, `DipoleElectrodeJoint`) posts
`ChargePacker` (`charge_packer.h`) through `ctx.md.comm->forward_comm` after
writing owned charges, before any force stage. This mirrors the documented
LAMMPS ELECTRODE contract: `fix electrode` forward-communicates the per-atom
charge after every conp solve so ghosts match owners before force evaluation.
This is part of the default MPI pipeline; nothing has to be registered.

### Invariant

\[
q_{\mathrm{ghost}}(\mathrm{tag}) \equiv q_{\mathrm{owner}}(\mathrm{tag})
\quad \text{at every force read, every step.}
\]

Because the halo transport is a memcpy of the owner value, the pin is
**bitwise** (tolerance 1e−15 e). The contract is documented behaviour of the
reference codes:

- A. P. Thompson et al., *Comput. Phys. Commun.* **271**, 108171 (2022),
  DOI [10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171)
  — LAMMPS forward/reverse ghost communication semantics (owner → ghost
  refresh of per-atom state).
- L. J. V. Ahrens-Iwers, M. Janssen, S. R. Tee, R. H. Meißner, *ELECTRODE:
  An electrochemistry package for atomistic simulations* (2022) — per-step
  conp charge solve; solved charges are forward-communicated
  (`comm->forward_comm`) before force evaluation.
- A. Marin-Laflèche et al., *MetalWalls* (2020) — the constant-potential MD
  loop this capability maps.

### System (2 ranks)

38-atom parallel-plate capacitor, box 20 × 10 × 16 Å (orthorhombic). Both
ranks run the whole system as a replica (`sim.set_serial_on_replica()`): the
electrode solve requires a complete Frame. CommBrick creates explicit periodic
image rows at every rank count, so the ghosts under test are the self-images
at the ±x / ±y faces; a remote ghost rides the same `ChargePacker` pass.

| Species | Type | Count | z [Å] | q₀ [e] |
| ------- | ---- | ----- | ----- | ------ |
| Bottom plate (Ψ = 0 V) | 1 | 15 (5×3 grid) | 5 | 0 (solved) |
| Top plate (Ψ = 1 V) | 2 | 15 (5×3 grid) | 11 | 0 (solved) |
| Electrolyte ions | 3 | 8 | 7–9.5 | ±0.25 (neutral) |

Pipeline (all defaults): `VelocityVerlet` with 0.1 fs + `NeighborList{3.0, 0.3}` +
`PairCoulCut{3.0}` + `ConstPotBO{η = 2 Å⁻¹}` (electroneutrality on, matrix
rebuilt per step, image range 0). 5 MD steps. A user-written Component
(`GhostChargeChecker` in the linked record) runs at the force phase and
compares every ghost row's charge against its owner's current value
(tag-matched via allgather). The same pipeline under a forced 2×1×1 spatial
decomposition (`ATV_FORCE_DIMS=2,1,1`) is rejected at frame binding.

Such a checker requests, in `declare_ghosts()`, stable `kAtom_tag` and
`kAtom_type` fields and a current `kAtom_charge` with
`GhostField::read_each_step`. The tag identifies the owner and the type
distinguishes electrodes from ions.

### Code

```cpp
cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
conp.set_rebuild_matrix_every_step(true);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_serial_on_replica();
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0001});
sim.set_neighbor(cpu::NeighborList<>{/*cutoff [Å]=*/3.0, /*skin=*/0.3});
sim.set_evaluator(cpu::PairCoulCut{3.0});
sim.on(md::Phase::pre_force).add_ref(conp, -50);
sim.build();
sim.run(frame, /*nsteps=*/5);
```

A new charge-writing Component keeps the invariant by overriding one virtual
(`component.h`, default `false`) and posting `ChargePacker` after the write:

```cpp
class MyChargeSolver : public cpu::Component {
    bool updates_owned_charges() const override { return true; }
    // ... solve at pre_force; then ChargePacker::forward(ctx).
};
```

### Accuracy

| Quantity | Expected | Tol | Notes |
| -------- | -------: | --- | ----- |
| max \|q_ghost − q_owner\| over all ghosts, ranks, steps [e] | **0** | **1e-15** | halo transport is a memcpy of the owner value — bitwise |
| electrode ghosts with \|q\| > 1e-12 e | **> 0** | exact | non-vacuous: electrode charges start at 0; only the refreshed solve makes ghosts nonzero |
| unresolved ghost tags | **0** | exact | every ghost must map to an owner |
| checker launches | **≥ 5** (one per step) | exact | invariant enforced on every step |
| decomposed `ConstPotBO` run | **rejected** (`requires a complete Frame`) | exact | no silent rank-local partial solve |

Without the refresh, the first check fails at the first step with max \|dq\| ≈
the solved electrode charge magnitude (~1e-2 e in this geometry).

### Limitations

- **Transport only.** A DD-aware global electrode solve does not exist; the
  decomposed combination is refused explicitly. Only the invariant that ghosts
  carry exactly what owners solved is pinned.
- **No migration exercised.** dt = 0.1 fs over 5 steps keeps every atom in
  place.
- **2 ranks.** Higher rank counts reuse the same halo endpoints but are not
  separately pinned.
- **Primary-cell solve** (image range 0) — the electrode physics is
  deliberately minimal; accuracy of the solve itself is pinned by the other
  sections.

## const-pot-charge-observer — Electrode charge observer {#const-pot-charge-observer}

`cpu::ElectrodeChargeObserver` (`electrode_charge.h`) is a Frame-immutable `Observer` that
sums `kAtom_charge` over owned atoms whose `kAtom_type` matches each configured
electrode type id. It does **not** solve charges — it measures whatever is on
the Frame (fixed charges, or charges written by a prior const-pot Component
such as `ConstPotBO`). Default bind is MD `end_of_step`, order +40.

### Observable

For electrode \(e\) identified by atom type \(t_e\),

\[
Q_e = \sum_{i\,\in\,\mathrm{owned}:\;\mathrm{type}_i = t_e} q_i
\quad[\mathrm{e}].
\]

Only **owned** local atoms contribute; ghosts are excluded so domain
decomposition cannot double-count charge. With MPI, electrode totals are
`MPI_Allreduce`’d over the domain cart communicator. Non-listed types never
enter the sums. Totals are available as `obs.total_charge(e)` and as Frame meta
`kElectrodeCharge` (first ≤3 electrodes packed into `MetaF64x3`).

### System (constant-charge parallel-plate toy)

The section uses **constant-charge** walls (\(q_i\) fixed at construction),
isolating the observer from the solvers and matching the LAMMPS twin
(`variable atom q` + `compute reduce sum` on type groups).

| Quantity | Value |
| -------- | ----- |
| Box | orthorhombic \(20\times 10\times 10\) Å |
| Left wall | type 1, 4 atoms, \(q_i = +0.125\) e |
| Right wall | type 2, 4 atoms, \(q_i = -0.125\) e |
| Electrolyte placeholders | type 3, 2 atoms, \(q_i = +1\) e (excluded) |
| Ensemble | none (`run 0` twin) — pure charge accounting |

Analytic totals (identical to the reduce-sum pin):
\(Q_L = 4\times 0.125 = +0.5\,\mathrm{e}\),
\(Q_R = 4\times(-0.125) = -0.5\,\mathrm{e}\).

### Code

```cpp
cpu::ElectrodeChargeObserver obs({1, 2}); // left type, right type

cpu::md::MD sim;
sim.set_units("metal");
// ... potentials, neighbor, integrator, const-pot / freeze as needed ...
sim.set_observer_ref(obs);   // default: end_of_step @ +40
sim.build();
sim.run(frame, /*nsteps=*/1);

const double Q_L = obs.total_charge(0);                     // [e]
const double meta_L = frame.meta.get(kElectrodeCharge)[0];  // same value
```

### Reference

Core **LAMMPS** (30 Mar 2026 - Development), metal units, `run 0`, no
pair/kspace.

### Accuracy

| Quantity | Atomiverse / pin | LAMMPS pin | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(Q_L\) [e] | \(+0.5\) | \(+0.5\) | \(10^{-12}\) | type-1 wall sum |
| \(Q_R\) [e] | \(-0.5\) | \(-0.5\) | \(10^{-12}\) | type-2 wall sum |
| \(Q_L + Q_R\) [e] | \(0\) | \(0\) | \(10^{-12}\) | electrodes alone (electrolyte excluded) |
| `meta` \(Q_L,Q_R\) | same as members | — | \(10^{-12}\) | `kElectrodeCharge[0,1]` |

The pin is an **exact finite sum** of fixed charges; it catches wrong type
selection, ghost double-counting, or unit mistakes.

### Limitations

- **Measure-only.** Pair with `ConstPotBO` / freeze / long-range Components
  for a full const-pot stack.
- **Type-keyed electrodes.** Membership is by `kAtom_type` list; group masks /
  tag lists are not supported.
- **Meta pack depth.** `kElectrodeCharge` publishes the first ≤3 electrodes;
  more electrodes remain available via `total_charges()`.
- **MPI.** The allreduce requires a domain cart communicator on
  `ctx.runtime.md.dd` when `mpi_size > 1`.
- Capacitance / charge-fluctuation statistics and potential profiles live on
  [electrode observables](md-electrode-observables.md#capacitance-charge-fluctuation).

## const-pot-il-edl-box — Ionic-liquid EDL production box {#const-pot-il-edl-box}

This **electric-double-layer (EDL) box** combines the components above: two planar honeycomb (graphene-like) carbon walls held at
\(\Psi = \mp 1\) V by `ConstPotBO` (CG solve + ASPC predictor, MetalWalls
graphite Gaussian width) sandwich a non-polarizable single-site coarse-grained
ionic liquid (12 cations + 12 anions, BMIM⁺/PF₆⁻-like), with LJ + `CoulLong` +
`KSpacePME` forces, frozen walls, and a short Nosé–Hoover NVT run. Between the
walls a charged electrolyte polarizes the electrodes far beyond the bare
vacuum-capacitor response — the EDL screening enhancement is the headline
observable.

Settings:

- **CG solve** (`tol` 1e-10, `max_iter` 5000) instead of
  the dense \(O(N^3)\) factorization.
- **ASPC predictor** (order 2) warm-starts each step's CG from
  the extrapolated charge history — the MetalWalls production path.
- η = **1.805132 Å⁻¹**: the MetalWalls graphite Gaussian width
  (0.955234 bohr⁻¹, MW example inputs).
- Image range 80 (truncated xy-image elastance; the empty capacitor
  approaches MetalWalls' 2D Ewald, the with-IL absolute \(Q\) does not).

### System

| Quantity | Value |
| -------- | ----- |
| Box | 17.04 × 17.216585 × 40 Å (orthorhombic, 3D PBC) |
| Walls | honeycomb C, \(a_{\mathrm{CC}}\) = 1.42 Å, 4-atom rect cell, 4×7 → **112 sites/wall** |
| Wall planes | z = 12 Å (type 2, Ψ = −1 V), z = 28 Å (type 3, Ψ = +1 V), frozen (`FixFreeze`) |
| IL gap | 16 Å interior < 24 Å periodic return path (EDL response dominates) |
| Ions | 12 + 12 single-site CG (±1 e, non-polarizable), deterministic 3×3(−centre)×3 grid, checkerboard + one swap per outer layer (nascent-EDL polarization) |
| Cation LJ | σ = 4.38 Å, ε = 0.026532 eV, m = 139.22 amu (BMIM⁺-like) |
| Anion LJ | σ = 5.06 Å, ε = 0.048815 eV, m = 144.96 amu (PF₆⁻-like) |
| Wall C LJ | σ = 3.37 Å, ε = 0.0023837 eV; **no wall-type diagonal** → zero intra-wall LJ (LAMMPS `neigh_modify exclude` analogue) |
| Electrostatics | `CoulLong{α=0.3 Å⁻¹, r_c=8 Å}` + `KSpacePME{α=0.3, spacing 0.5 Å, order 5}` |
| Neighbor / LJ cutoff | 10 Å + 0.5 skin / 10 Å |
| Const-pot | η = 1.805132 Å⁻¹, CG tol 1e-10, ASPC order 2, electrode-only neutrality |
| NVT | VelocityVerlet dt = 1 fs, Nosé–Hoover 400 K τ = 100 fs, 600 steps, `InitVelocity{400 K, seed 11}` |

Ion sizes/masses follow the coarse-grained imidazolium family of Roy &
Maroncelli, *J. Phys. Chem. B* **114**, 12629 (2010) and Merlet et al.,
*J. Phys. Chem. C* **116**, 7687 (2012) — each ion reduced to its dominant
interaction site. The section pins solver algebra and physics invariants,
**not** FF-sensitive observables.

### Code

```cpp
cpu::md::ConstPotBO cpot(/*eta [1/Å]=*/1.805132);
cpot.add_electrode(/*type=*/2, /*Psi [V]=*/-1.0);
cpot.add_electrode(/*type=*/3, /*Psi [V]=*/+1.0);
cpot.set_xy_image_range(80);
cpot.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);  // large-electrode CG route
cpot.set_convergence(1e-10);
cpot.set_max_iter(5000);
cpot.set_predictor(2);             // ASPC warm start

cpu::ElectrodeChargeObserver qobs({2, 3});
cpu::PotentialProfile psi(/*n_bins=*/80, /*z_min=*/0.0, /*z_max=*/40.0);
cpu::SpeciesDensityProfile rho({0, 1}, /*n_bins=*/32, /*z_min=*/12.0,
                               /*z_max=*/28.0);

// Lorentz–Berthelot values of the ion–wall rows
const double eps_cw = std::sqrt(0.026532 * 0.0023837), sig_cw = 0.5 * (4.38 + 3.37);
const double eps_aw = std::sqrt(0.048815 * 0.0023837), sig_aw = 0.5 * (5.06 + 3.37);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_observer(cpu::md::InitVelocity{/*T [K]=*/400.0, /*seed=*/11u});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.001});
sim.set_thermostat(cpu::md::NoseHoover{/*T [K]=*/400.0, /*tau [ps]=*/0.1, /*dt [ps]=*/0.001});
sim.set_evaluator(cpu::PairLJCut{{{0, 0, 0.026532, 4.38},   // cation
                                  {1, 1, 0.048815, 5.06},   // anion
                                  {0, 2, eps_cw, sig_cw},   // ion–wall rows;
                                  {0, 3, eps_cw, sig_cw},
                                  {1, 2, eps_aw, sig_aw},   // no wall diagonal
                                  {1, 3, eps_aw, sig_aw}},
                                 /*cutoff=*/10.0});
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/10.0, /*skin=*/0.5});
sim.on(md::Phase::force).add(cpu::CoulLong{/*alpha=*/0.3, /*cutoff=*/8.0});
sim.set_evaluator(cpu::KSpacePME{/*alpha=*/0.3, /*spacing=*/0.5, /*order=*/5});
sim.set_observer(std::move(cpot));
sim.set_observer(cpu::md::FixFreeze{2});
sim.set_observer(cpu::md::FixFreeze{3});
sim.set_observer_ref(qobs);
sim.set_observer_ref(psi);
sim.set_observer_ref(rho);
sim.build();
sim.run(frame, 600);                  // 0.6 ps NVT at 400 K

double dpsi = psi.psi()[56] - psi.psi()[24];  // Ψ(z_R) − Ψ(z_L) [V]
double n0 = rho.mean_density(0, /*bin=*/0);   // cation run-mean ρ_s(z) [1/Å³]
```

### Reference

MetalWalls `c8ad175d` on the empty and filled twin boxes:

| case | MW \(Q_{\mathrm{left}}\) [e] | MW \(Q_{\mathrm{right}}\) [e] |
|------|------------------------------|-------------------------------|
| empty | **−2.076457628129008×10⁻¹** | **+2.076457628129015×10⁻¹** |
| with-IL | −4.818386149307364 | +4.818386149307384 |

ATV's empty capacitor at image range 80 (\(|Q|\approx 0.2076\,e\))
matches MetalWalls to ~0.5 %.
The with-IL absolute \(Q\) under the image sum (~1.36 e) does not approach the
MetalWalls Ewald value (~4.82 e), so only screening order, polarity and
neutrality of the with-IL solve are compared.

### Accuracy

Step-0 BO solves on the exact initial geometry (CG at tol 1e-12):

| Quantity | ATV check | Pin | Tol | Notes |
| -------- | -------: | --: | --- | ----- |
| empty capacitor \(Q_{\mathrm{left}}\), \(Q_{\mathrm{right}}\) [e] | within tol of pin | **∓2.0765e−01** (MetalWalls) | rel ≤ **2 %** | IL charges zeroed |
| EDL screening | \(\lvert Q\rvert_{\mathrm{IL}} > \lvert Q\rvert_{\mathrm{empty}}\) | MetalWalls ordering | exact | electrolyte enhances induced charge |
| polarity | \(Q_{\mathrm{left}} < 0 < Q_{\mathrm{right}}\) | same | exact | matches ΔΨ = ∓1 V |
| electrode neutrality [e] | residual | ~0 | ≤ **1e−8** | both solves |

Run-time invariants over 600 fs NVT (trajectory-dependent, therefore asserted
as invariants):

| Invariant | Check |
| --------- | ---- |
| finite \(E\), \(K > 0\), finite charges | every 100-step chunk |
| \(\lvert Q_L + Q_R\rvert\) [e] | ≤ **1e−6** each chunk |
| polarity after 600 fs | \(Q_L < 0 < Q_R\) |
| walls immobile | max \(\lvert\Delta z\rvert\) ≤ **1e−10** Å |
| \(\Psi(z)\) (80 bins over [0, 40 Å)) | \(\Psi(z_R) - \Psi(z_L) > 0\) (applied ΔΨ = +2 V) |
| ion confinement (32 bins over [12, 28 Å)) | all 12+12 ions between the walls at the final step |
| run-mean profile normalization | \(\sum_z \rho_s A\,dz = 12 \pm\) **1e−6** per species |
| EDL layering (4 Å first layer) | printed diagnostics (0.6 ps — not asserted) |

### Limitations

- **Single-site CG IL, non-polarizable, unscaled ±1 e charges** — not
  FF-sensitive observables (density profiles, differential capacitance vs
  experiment). Polarizable ILs are on [polarizable](md-polarizable.md#pim-npt-polarizable-il).
- **0.6 ps trajectory**: EDL layering numbers are printed diagnostics, not
  converged structure.
- **Planar walls.**

## per-electrode-eta — Per-electrode Gaussian width η {#per-electrode-eta}

Each electrode group carries its own Gaussian width \(\eta_e\) [1/Å] instead
of one shared value — MetalWalls' per-`species` `charge gaussian` input —
through the 3-argument `ConstPotBO::add_electrode(type, Psi, eta)` overload;
the 2-argument overload inherits the shared constructor `eta` (a group `eta`
of 0 means "inherit"). Dissimilar widths mix in the off-diagonals via
\(\eta_{ij}=\eta_i\eta_j/\sqrt{\eta_i^2+\eta_j^2}\); only the elastance
elements (\(A_{ii}\), \(A_{ij}\), \(b_i\)) change, so electroneutrality, TF
hardness, CG and ASPC compose unchanged. Widths are per electrode
*group*, not per atom.

### Method

Closed-form elements (Reed, Lanning, Madden, *J. Chem. Phys.* **126**, 084704
(2007), DOI [10.1063/1.2464084](https://doi.org/10.1063/1.2464084); Scalfi et
al. (2020); MetalWalls *JOSS* **5**(53), 2373 (2020)):

\[
A_{ii} = k_e\sqrt{2/\pi}\;\eta_i,
\qquad
A_{ij} = k_e\,\frac{\mathrm{erf}(\eta_{ij} r_{ij})}{r_{ij}},
\qquad
\eta_{ij} = \frac{\eta_i\eta_j}{\sqrt{\eta_i^2+\eta_j^2}},
\]

with RHS \(b_i = k_e\,q_j\,\mathrm{erf}(\eta_i r)/r\). Smaller \(\eta\) (wider
Gaussian) lowers \(A_{ii}\), so at fixed \(\Delta\Psi\) the induced charge —
and the capacitance — grows monotonically as either wall's width shrinks.
MetalWalls uses exactly this convention (`etaij` in its 2D short-range
kernel, the \(\sqrt{2}\,\eta_i\) self term, and the same RHS).

### Case 1 — two-site vacuum capacitor, dissimilar η (exact pin)

| Quantity | Value |
| -------- | ----- |
| \(\eta_1\) (bottom) | **1.979** Å⁻¹ (LAMMPS ELECTRODE default, Ahrens-Iwers et al. 2022; MetalWalls `charge gaussian 1.04724169991593` bohr⁻¹) |
| \(\eta_2\) (top) | **0.955** Å⁻¹ (a deliberately dissimilar width; MetalWalls' graphite width is 0.955234657 bohr⁻¹ = 1.805131886 Å⁻¹) |
| Separation \(d\) | 4 Å (sites at \(z = 18, 22\) Å; cubic box 40 Å) |
| \(\Psi_{\mathrm{bot}},\Psi_{\mathrm{top}}\) | 0 V, 1 V (\(\Delta\Psi=1\) V) |
| Electroneutrality | on (\(Q_2=-Q_1\)); default image range 0 (image-free) |

\[
Q = \frac{\Delta\Psi}{A_{11}+A_{22}-2A_{12}} = \mathbf{0.037722099576314}\ e,
\]

using the metal Coulomb constant \(k_e=14.3996454784878811182\) eV·Å/e²,
with \(A_{11}=22.737235265665812\), \(A_{22}=10.972238341945857\),
\(A_{12}=3.599907257839759\), \(\eta_{12}=0.860091344088193\) Å⁻¹. Shared-η
twins of the same geometry bracket it:
\(Q(\eta{=}1.979\ \text{shared}) = 0.026126954986813\ e <
Q_{\mathrm{mixed}} < Q(\eta{=}0.955\ \text{shared}) \approx 0.0678\ e\).

**MetalWalls `c8ad175d` confirmation.** MetalWalls is always periodic, so its
twin carries the 2D image lattice (\(L_z = 20\,L_{xy}\)) and the pin is the
\(L\to\infty\) limit after removing the absolutely convergent dipole-lattice
term. At \(L_{xy} = 320\) Å MetalWalls prints
\(Q_{\mathrm{top}} = 0.037722009201931\) e, image-corrected
\(Q_{\mathrm{iso}} = 0.037722099576710\) e, within 1.1e-11 relative of the metal
closed form. Both
shared-η twins close the same way (MetalWalls 0.026126954987021 and
0.067816772335944 e), which confirms the per-electrode \(\eta_{ij}\) mixing rule.

### Case 2 — multi-atom two-wall, mixed η, 2D xy Gaussian images

2×2-atom square walls (\(a = 2\) Å, \(L_x=L_y=4\) Å) at \(z = 8\) and 13 Å
(separation 5 Å) in a 4×4×24 Å box; \(\eta_{\mathrm{bot}}=1.979\),
\(\eta_{\mathrm{top}}=0.955\) Å⁻¹, \(\Delta\Psi=1\) V,
image range 100. Asserted: electroneutrality, the sign of
\(Q_{\mathrm{top}}\) follows \(\Delta\Psi\), the mixed-η solution lands
**strictly between** its two shared-η twins, and the 3-arg overload at equal
η reproduces the 2-arg shared path (≤ 1e-14 e/site). The charge itself is not
pinned: at \(R = 100\) it sits +0.631 % above the converged MetalWalls value
\(1.980450776415\times10^{-2}\) e (3×3 supercell), and the image sum
Richardson-extrapolates to it within 1.7e-8.

### Code

```cpp
cpu::Frame frame(2);
const double z[2] = {18.0, 22.0};          // x = y = 0
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_z)[i] = z[i];
    frame.span(kAtom_type)[i] = i + 1;
    frame.span(kAtom_mass)[i] = 196.97;
    frame.span(kAtom_tag)[i] = i + 1;
}
frame.box = cpu::Box::cubic(40.0);

cpu::md::ConstPotBO conp(/*shared eta [1/Å]=*/2.0);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0, /*eta [1/Å]=*/1.979);
conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0, /*eta [1/Å]=*/0.955);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{12.0, 0.5});
sim.set_evaluator(cpu::PairCoulCut{12.0});
sim.set_integrator(cpu::md::VelocityVerlet{0.0});
sim.on(md::Phase::pre_force).add_ref(conp, -50);
sim.build();
sim.run(frame, 1);

const double q_top = conp.total_charge(1);        // [e] → 0.037722099576314
const double resid = conp.neutrality_residual();  // ≤ 1e-12
```

### Accuracy

| Quantity | Atomiverse check | Pin | Tol | Notes |
| -------- | --------------: | --: | --- | ----- |
| Case 1 \(Q_{\mathrm{top}}\) [e] | within rel 1e-9 of pin | **+0.037722099576314** | rel ≤ **1e-9** | \(\eta_1=1.979\), \(\eta_2=0.955\) Å⁻¹, \(d=4\) Å, \(\Delta\Psi=1\) V |
| Case 1 \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-12}\) | 0 (electroneutral) | **1e-12** | projector on |
| Case 2 \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-10}\) | 0 (electroneutral) | **1e-10** | 2×2 walls, image range 100 |
| Case 2 \(\mathrm{sign}(Q_{\mathrm{top}})\) | \(+1\) at \(\Delta\Psi=+1\) V | \(+\) | exact | capacitive polarity |
| Case 2 bracket \(Q^{\eta=1.979} < Q^{\mathrm{mixed}} < Q^{\eta=0.955}\) | required | strict ordering | exact | smaller η ⇒ smaller \(A_{ii}\) ⇒ more charge |
| 3-arg `add_electrode` at equal η vs 2-arg shared path [e/site] | identical | 0 | **1e-14** | overload equivalence |

The 1e-9 tolerance compares the code with the closed form at the same
\(k_e\); the agreement with MetalWalls is given above.

### Performance

Matched twin (4×4×24 Å box, 2×2 walls, one BO solve, single rank,
`OMP_NUM_THREADS=1`): MetalWalls 0.32–0.76 s (median 0.44) for one solve plus
2D Ewald setup and I/O; the ATV section 0.04 s for five BO solves. Ratio
≈ 0.09, start-up dominated on both sides, not a kernel benchmark.

### Limitations

- **Vacuum capacitors only.** No electrolyte term \(b_i\) at mixed η, and only
  the dense solver.

## gaussian-electrode-charge — Gaussian electrode charge kernels {#gaussian-electrode-charge}

Electrode atoms are modelled as **normalized 3D Gaussian charge densities** of
width \(\eta\) [Å⁻¹], not point charges. This section covers the closed-form
Coulomb Green function (Reed–Lanning–Madden; MetalWalls electrode Gaussians)
as a real-space pair potential `cpu::PairGaussianCoul`
(`pair_gaussian_coul.h`) and the
header-only math `cpu::GaussianChargeKernel` (`gaussian_charge.h`) behind the
BO matrix \(A\). `PairGaussianCoul` takes a hard cutoff, a per-`kAtom_type`
\(\eta\) table (\(\eta\le 0\) ⇒ point ion) and a self-energy flag (default
**on**); it is a `NeighborConsumer`, so the driver requires a neighbor list.

The [Python example](../../user-guide/python.md#fixed-gaussian-charges)
uses `atv.potentials.pair.GaussianCoul(3.0, [0.0, 0.8])` for a point ion and a Gaussian
site. Supply fixed charges on the frame. To isolate the interaction term,
pass `include_self=False` and rerun with the same neighbor list settings.
The difference in energy is the diagonal below. Forces and virials stay
unchanged. Use the BO solve above when charges must respond to potential.

### Method

\[
\rho_i(\mathbf{r}) = q_i \frac{\eta_i^3}{\pi^{3/2}}
  e^{-\eta_i^2|\mathbf{r}-\mathbf{R}_i|^2},
\qquad
\eta_{ij}=\frac{\eta_i\eta_j}{\sqrt{\eta_i^2+\eta_j^2}},
\quad
G_{ij}(r)=\frac{\mathrm{erf}(\eta_{ij} r)}{r},
\quad
G_{ii}=\eta_i\sqrt{\frac{2}{\pi}}.
\]

\[
U=k_e\Big[
  \sum_{i<j} q_i q_j G_{ij}(r_{ij})
  +\tfrac12\sum_i q_i^2 G_{ii}\Big].
\]

| Pair kind | Kernel |
| --------- | ------ |
| Gaussian–Gaussian | \(G=\mathrm{erf}(\eta_{ij} r)/r\); self \(G_{ii}\) when enabled |
| Gaussian–point | \(\eta_j\le 0\) flag ⇒ \(\eta_{ij}=\eta_i\) |
| Point–point | \(G=1/r\); **no** self term |

Forces use the analytic radial derivative

\[
\frac{dG}{dr}
  = \frac{2\eta_{\mathrm{eff}}}{\sqrt{\pi}}
    \frac{e^{-(\eta_{\mathrm{eff}} r)^2}}{r}
    - \frac{\mathrm{erf}(\eta_{\mathrm{eff}} r)}{r^2}
\]

(point–point: \(-1/r^2\)).

**Why not point-charge \(A\).** Replacing the Gaussian kernel by
\(A_{ij}=k_e/r_{ij}\) (no self diagonal) drops \(G_{ii}\) and
replaces \(\mathrm{erf}(\eta r)/r\) by \(1/r\); on the two-site toy below
\(Q\) changes by \(O(1)\) and **flips sign**. Electrode \(A\) must use the
Gaussian kernel; point-charge \(A\) is a documented approximation only.

### System

Fixed-\(Q\) energy: cubic box \(L=100\) Å, cutoff **40** Å (every pair inside
the cutoff, so the neighbor list changes which loop runs, never which pairs
are summed).

| Atom | type | \(\eta\) [Å⁻¹] | \(q\) [e] | \((x,y,z)\) [Å] |
| ---- | ---- | -------------- | --------- | --------------- |
| L0 | 1 | 1.0 | +0.25 | (0, 0, 0) |
| L1 | 1 | 1.0 | +0.25 | (2, 0, 0) |
| R0 | 1 | 1.0 | −0.25 | (0, 0, 10) |
| R1 | 1 | 1.0 | −0.25 | (2, 0, 10) |
| ion | 0 | point (\(\le 0\)) | +1 | (1, 0, 5) |

Toy BO: two Gaussian sites at \(z=0\) and \(z=L=10\) Å, \(\eta=1.0\) Å⁻¹,
\(\Psi=(+0.5,-0.5)\) eV/e, neutrality \(Q_1+Q_2=0\):

\[
Q_1=\frac{\Psi_1-\Psi_2}{2(A_{11}-A_{12})},\quad
A_{11}=k_e\,G_{ii},\quad
A_{12}=k_e\,G(L).
\]

| Model | \(A_{11}\) | \(A_{12}\) | \(Q_1\) [e] |
| ----- | ---------- | ---------- | ----------- |
| Gaussian | \(k_e\,\eta\sqrt{2/\pi}\) | \(k_e\,\mathrm{erf}(\eta_{\mathrm{eff}} L)/L\) | **+0.0497547575043** |
| Point-charge \(A\) (approx) | 0 (no self) | \(k_e/L\) | −0.347230770887 |

### Code

```cpp
cpu::Evaluate eval;
eval.set_units("metal");
eval.set_evaluator(cpu::PairGaussianCoul{
    /*cutoff [Å]=*/40.0,
    /*eta_by_type=*/{0.0, 1.0},  // type 0 point, type 1 Gaussian
    /*include_self=*/true});
eval.set_neighbor(cpu::NeighborList<>{40.0, /*skin=*/1.0});
eval.build();
eval.run(f);
const double E = f.meta.get(kEnergy);  // [eV]

// Math-only (BO matrix elements; no Frame):
const double Gii = cpu::GaussianChargeKernel::self_greens(/*eta=*/1.0);
const double Gij = cpu::GaussianChargeKernel::greens(/*r=*/10.0, 1.0, 1.0);
// A_ij = units::coulomb * G_ij  [eV/e²]
```

### Reference and accuracy

Reference = **literature**: Reed, Lanning, Madden, *J. Chem. Phys.* **126**,
084704 (2007) Gaussian-charge Coulomb and the MetalWalls / Scalfi electrode
form. The pins are closed-form evaluations of the same published Green
function MetalWalls uses, with \(k_e=\) `units::coulomb`.

| Quantity | Atomiverse / pin | Literature | Tol | Notes |
| -------- | ---------------: | ------------------: | --- | ----- |
| \(E\) [eV] (fixed \(Q\)) | **1.9386897194715** | same closed form | \(\lvert\Delta E\rvert < 10^{-9}\) eV | Direct eval of Reed/MW \(G\) |
| \(Q_1\) [e] (Gaussian \(A\)) | **+0.0497547575043** | same closed form | \(\lvert\Delta Q\rvert < 10^{-9}\) e | Two-site BO + neutrality |
| \(\lvert Q_1^{\mathrm{gauss}}-Q_1^{\mathrm{point}}\rvert\) | \(> 10^{-6}\) e (required) | documents point-\(A\) error | — | Point \(A\): \(Q_1=-0.347230770887\) e |
| \(\lim_{r\to 0} G(r)\) vs \(G_{ii}\) | matched | analytic limit | \(10^{-6}\) | |

### Limitations

- **Real-space pair only.** `PairGaussianCoul` has a hard cutoff and no
  reciprocal partner. For periodic Gaussian electrodes use the
  [open-z Ewald cell](#open-z-ewald-cell).

## electrode-charge-predictor — Kolafa ASPC warm-start for const-pot CG {#electrode-charge-predictor}

With fixed electrodes, the matrix \(A\) stays constant while moving ions
change \(h=\Psi-b\). Both finite cells and [open-z Ewald slabs](#open-z-ewald-cell)
support `set_solver("cg")` and default to `"cholesky"`. Use
`bo.set_predictor(2)` to start extrapolating on the fourth physical step.
A slab projects each guess onto the current compensating charge before CG.

In a finite cell, CG solves \(Av=h\) and stops at \(\lVert h-Av\rVert_2 \leq \mathrm{tol}\,\lVert h\rVert_2\).
The default tolerance is \(10^{-10}\). Exceeding the iteration cap (default
500 per right-hand side) raises `RuntimeError`. Read the settings through
`solver`, `tol`, `max_iter` and `predictor_order`. The count `last_iters`
excludes cached constraint solves. It is zero for Cholesky and for an
already converged CG guess. Check `last_used_predictor` to see whether
the last CG solve started from the extrapolated vector. Both diagnostics
remain readable after the driver releases the solver. A new build resets them.

For a total charge target \(t\), the solver caches \(u=A^{-1}\mathbf 1\)
and writes \(Q=v+u(t-\mathbf 1^Tv)/(\mathbf 1^Tu)\) to the Frame.
For \(e=AQ+b-\Psi\), `solve_residual` is \(\lVert e\rVert_\infty\).
The signed `potential_offset` is the mean of \(e\) under neutrality
projection and zero otherwise. Fixed-charge groups already include their
multipliers in their solved potentials. The `constrained_residual` is the
largest absolute error after subtracting the offset. All three diagnostics
and the tag-ordered `ion_potentials` (\(b\), including any applied field)
use run energy per charge, volts in metal units.

### Method

With order \(K>0\), the last \(K+1\) converged vectors (unconstrained
\(v_m\) in finite cells, physical \(Q_m\) in slabs)
\(\{Q_{n-K},\ldots,Q_n\}\) (oldest → newest) predict

\[
Q^{\mathrm{pred}}_{n+1} = \sum_{k=0}^{K} \omega_k\, Q_{n-K+k},
\]

with Kolafa's coefficients (J. Comput. Chem. **25**, 335 (2004), Eq. 10)

\[
B_j = (-1)^{j+1}\, j\, \frac{\binom{2K+2}{K+1-j}}{\binom{2K}{K}},
\qquad \omega_{K+1-j} = B_j .
\]

For \(K=2\): \(\omega = \{1/2,\ -2,\ 5/2\}\), i.e.
\(Q^{\mathrm{pred}}_{n+1} = \tfrac12 Q_{n-2} - 2 Q_{n-1} + \tfrac52 Q_n\); for
MetalWalls' \(K=5\),
\(B = \{22/7,\,-55/14,\,55/21,\,-22/21,\,5/21,\,-1/42\}\) newest → oldest.

These are **not** Lagrange (polynomial) extrapolation coefficients. ASPC is
exact only through degree 1 — \(\sum_j B_j = 1\) and \(\sum_j j B_j = 0\), so a
linear history \(Q_m = m\) predicts \(Q_{n+1} = n+1\) exactly, while a quadratic
history \(Q_m = m^2\) is deliberately damped (\(K=2\) gives 8, not the Lagrange
9). That damping makes the predictor-corrector pair unconditionally stable.

The `ConstPotBO` CG path starts from `ChargeASPC::predict`, solves to
convergence and records that solution with `ChargeASPC::record`. Kolafa's
corrector, which blends the converged and the predicted charges, is not
applied.

### System

| Item | Setting |
| ---- | ------- |
| ASPC order | \(K=5\) coeffs == MetalWalls `B1..B6` (rel ≤ 1e-15); \(K=2\) coeffs \(\{1/2,-2,5/2\}\) (exact) |
| CG vs dense | 4-atom madelung family, image range 0, \(\eta=2\) Å⁻¹, \(\Psi=(0,1)\) V |
| CG iter comparison | 3×3 atoms/wall (**18** electrode sites) + 4 ions, \(L_{xy}=6\) Å, \(L_z=20\) Å |
| Drift protocol | electrolyte \(z\) shifts each launch so \(b\) changes; primary cell only; 16 steps |
| Neutrality | on; \(\lvert\sum Q_i\rvert \le 10^{-8}\,e\) |

### Python example

Two Gaussian sites with \(\eta=1\) Å⁻¹ sit 4 Å apart in vacuum. The
electrode-only neutrality constraint gives charges of about
\(\pm 0.06337479826\,e\) and a common offset of \(-0.5\) V.
The zero field keeps the sites at rest.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(2, 20.0))
atoms.insert("z", np.array([18.0, 22.0]))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("charge", np.zeros(2))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
atv.units.annotate(frame, "metal")

bo = atv.md.ConstPotBO(1.0)
bo.add_electrode(1, 0.0)
bo.add_electrode(2, 1.0)
bo.set_solver("cg")
bo.set_convergence(1e-13)
bo.set_max_iter(100)
bo.set_predictor(2)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.1))
md.set_evaluator(atv.md.FixEfield(0, 0, 0))
md.set_observer(bo)
md.run(frame, 3)
assert bo.predictor_history_size == 3 and not bo.last_used_predictor
md.run(frame, 1)
assert bo.last_used_predictor and bo.last_iters == 0
print(frame["atoms"]["charge"], bo.potential_offset, bo.constrained_residual)

history = atv.md.ChargeASPC(order=2)
assert history.predict() is None
for n in range(3):
    history.record([n, n * n])
assert history.predict() == [3, 8]
history.reset()
```

Both `bo.set_predictor(K)` and `atv.md.ChargeASPC(K)`
accept integer orders from 0 through 30. Higher orders raise `OverflowError`
because the binomial products for the Kolafa weights exceed 64 bits.
Order zero disables prediction and recording on `ConstPotBO`. A standalone
`ChargeASPC(0)` needs one sample and repeats the latest charge vector.

At positive order CG and Cholesky both record the converged vector
after each successful physical step. Initialization and trial
evaluations leave the history alone. Consecutive runs on the same unedited
Frame continue the history. A new Frame clears it. In slabs, external
edits to positions, charges or the cell also restart prediction.
Sorting and matrix refresh during integration preserve the history.

In both finite cells and slabs, changing \(K\) immediately clears the
history, sets `bo.last_used_predictor` to `False` and empties
`bo.last_slab_guess`. The iteration count `bo.last_iters` stays unchanged.
This also applies when you disable prediction with `bo.set_predictor(0)`.
Restore the desired order to restart prediction with an empty history.
Setting the current order again preserves the history and all three diagnostics.

The standalone `ChargeASPC` defaults to order 2 and has independent history.
Supply nonempty vectors in consistent site order and units (charges in e).
`predict()` returns a new list once \(K+1\) samples are available.
`coefficient(k)` indexes the window from oldest (0) to newest (\(K\)).
Both `history_size` and the solver's `predictor_history_size` include the
spare slot, so they can reach \(K+2\). Standalone `reset()` clears the
stored vectors and allows a new vector length.

### Code

```cpp
cpu::electrodes::ChargeASPC aspc(/*order K=*/2);
// coefficient(k): k=0 oldest in the K+1 window → {1/2, -2, 5/2}
cpu::electrodes::ChargeASPC mw(/*order K=*/5);
assert(mw.coefficient(5) == 22.0 / 7.0);   // B1
for (int n = 0; n <= 2; ++n)
    aspc.record(std::vector<double>{static_cast<double>(n)});
std::vector<double> pred;
const bool ok = aspc.predict(pred);  // needs K+1 history points; pred[0] == 3

cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
conp.set_solver(cpu::md::ConstPotBO::Solver::ConjugateGradient);  // iterative path required for ASPC gain
conp.set_convergence(1e-10);
conp.set_max_iter(500);
conp.set_predictor(2);      // K=2; 0 = cold start every step

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{12.0, 0.5});
sim.set_evaluator(cpu::PairCoulCut{12.0});
sim.set_integrator(cpu::md::VelocityVerlet{0.0});
sim.on(md::Phase::pre_force).add_ref(conp, -50);
sim.build();
for (int s = 0; s < 16; ++s) {
    // ... shift electrolyte z on the Frame ...
    sim.run(frame, 1);         // continuable: BO/ASPC state persists
}
// after K+1 records: conp.last_used_predictor() == true;
// conp.last_iters() = CG iterations of the last solve
```

### Reference

MetalWalls `c8ad175d` hard-codes the \(K=5\) row in
`src/electrode_charge.F90:572-577` and applies it to the six stored charge
vectors. It cannot switch the predictor off and starts from the previous step
otherwise, so the number of saved iterations cannot be compared with it. See
also A. Coretti et al., *J. Chem. Phys.* **157**, 184801 (2022).

### Accuracy

| Quantity | Atomiverse | Reference / theory | Tol | Notes |
| -------- | --------------------: | --------------: | --- | ----- |
| ASPC \(K=5\) coeffs | \(\{22/7,-55/14,55/21,-22/21,5/21,-1/42\}\) | MetalWalls c8ad175d `electrode_charge.F90:572-577` | rel ≤ **1e-15** | `ChargeASPC::coefficient` |
| ASPC \(K=2\) coeffs \(\omega\) | \(\{1/2,-2,5/2\}\) | Kolafa 2004 Eq. 10 | **exact** | `ChargeASPC::coefficient` |
| Linear history predict | \(Q_k=k\) → \(Q^{\mathrm{pred}}=3\) after \(\{0,1,2\}\) | degree-1 exact | abs ≤ **1e-12** | |
| Quadratic history damped | \(Q_k=k^2\) → 8 (Lagrange would give 9) | ASPC-vs-Lagrange discriminator | abs ≤ **1e-12** | |
| CG \(Q_{\mathrm{top}}\) vs dense Cholesky | same madelung RHS | dense BO twin | abs ≤ **1e-8** e | `set_solver` |
| Mean CG iters, post history fill | warm **<** cold | MW ASPC intent | **strict inequality** | observed cold≈6, warm≈5 on 18-site plate |
| ASPC engaged after fill | `last_used_predictor() == true` from step \(K+2\) at \(K=2\) and \(K=5\) | needs \(K+1\) records | exact | 16-step drift protocol |
| \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-8}\) | neutrality on | **1e-8** | every warm launch |
| Polarity at \(\Delta\Psi=+1\) V | \(Q_{\mathrm{top}}>0\), \(Q_{\mathrm{bot}}<0\) | capacitive | sign only | multi-site end state |

### Limitations

- **ASPC gain requires the conjugate-gradient solver.** Dense Cholesky ignores
  the predictor for iteration counts (`last_iters()` is 0 on dense).
- **History fill latency.** Prediction needs \(K+1\) successful `record`
  calls. The first \(K+1\) physical steps use a cold start. Order zero disables prediction in `ConstPotBO`.
- **Finite-cell neutrality.** The solver records the unconstrained solution
  before projecting the charges written to the Frame.

## freeze-electrode-atoms — Freeze wall atoms (`FixFreeze`), LJ NVE {#freeze-electrode-atoms}

Immobile electrode (wall) atoms under classical LJ MD: selected atom **type**
rows keep \(v=\mathbf{0}\) and fixed positions while the fluid evolves under
NVE velocity-Verlet. `cpu::md::FixFreeze{type_id}` (`fix_freeze.h`) is a `Constraint` / `ConstraintProvider`
bound into the MD preset's stages — the LAMMPS twin of
`fix setforce 0.0 0.0 0.0` on a wall group plus `velocity wall set 0 0 0`, and
the same end-state as MetalWalls' `mobile = false` electrodes.

### Method

LAMMPS (`fix_setforce.cpp`, type groups):

\[
\mathbf{F}_i \leftarrow \mathbf{0}
\quad\text{for } i\in\text{wall group, after force accumulate (post\_force).}
\]

With \(\mathbf{v}_i(0)=\mathbf{0}\) and \(\mathbf{F}_i=\mathbf{0}\),
velocity-Verlet leaves wall positions unchanged. `FixFreeze` is a superset:

| Stage | Binding | Action |
| ----- | ------- | ------ |
| `post_force` | order \(+1000\) | zero \(\mathbf{F}\) on frozen type (after physical + Langevin at \(+500\)) |
| `post_integrate` | order \(0\) | restore build-time \(\mathbf{x}\) by tag; zero \(\mathbf{v}\) |
| `final_integrate` | order \(+200\) | re-zero \(\mathbf{v}\) after the final half-kick |

At `build()` wall rows are resolved, positions snapshotted keyed by stable
global **tag**, and wall \(v\)/\(F\) zeroed (so `InitVelocity` cannot leave
wall momentum). `ConstraintProvider::n_constraints` reports **3 DOF per frozen
atom** so Ndof-consuming thermostats stay consistent. Selection is one integer
type id; multi-type freeze composes several `FixFreeze`.

### System

| Quantity | Value |
| -------- | ----- |
| Box | cubic \(L = 10\) Å, PBC |
| Wall (type 2) | 4 atoms at \((2,2,0)\), \((2,6,0)\), \((6,2,0)\), \((6,6,0)\) Å; mass 196.9665 amu |
| Fluid (type 1) | 4 atoms at \(z=3.5\) above each wall site; mass 39.948 amu |
| Pair | LJ 12-6, \(\varepsilon = 0.010341\) eV, \(\sigma = 3.4\) Å, \(r_c = 8.0\) Å (all type pairs) |
| Neighbor | skin 0.3 Å |
| Ensemble | NVE velocity-Verlet, \(\Delta t = 1\) fs |
| Steps (correctness) | 1000 |
| Wall initial \(v\) | \(\mathbf{0}\) |
| Fluid initial \(T\) | Maxwell–Boltzmann 200 K (seed 99; RNG **not** bit-matched to LAMMPS) |

### Code

```cpp
cpu::md::MD sim;
sim.set_units("metal");
sim.set_evaluator(cpu::PairLJCut{/*eps [eV]=*/0.010341, /*sigma [Å]=*/3.4,
                                 /*cutoff [Å]=*/8.0});
sim.set_neighbor(cpu::NeighborList<>{8.0, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.001});
sim.set_observer(cpu::md::InitVelocity{/*T [K]=*/200.0, /*seed=*/99u});
sim.set_observer(cpu::md::FixFreeze{/*wall type=*/2});
sim.build();
sim.run(frame, 1000);
```

### Reference and accuracy

LAMMPS 30 Mar 2026 - Development, `fix setforce 0.0 0.0 0.0` on group `wall`; the dump after 1000
steps shows the wall atoms at create coordinates with
zero velocities.

| Observable | Atomiverse / pin | LAMMPS | Tol | Notes |
| ---------- | ---------------: | -----: | ---------- | ----- |
| Wall positions after 1000 steps | create \((2,2,0)\), \((2,6,0)\), \((6,2,0)\), \((6,6,0)\) Å | identical (dump) | \(\max\|x_i(t)-x_i(0)\| \le 10^{-10}\) Å | by stable tag (sort-safe) |
| Wall velocities | all components 0 | all components 0 | \(\max\|v\| \le 10^{-12}\) | |
| Wall \(z\) span | \(z\in[0,0]\) | same | exact | throughout |
| Fluid displacement | \(\ge 1\) atom moves | fluid free under LJ | \(\max\) fluid disp \(> 10^{-3}\) Å | freeze is **selective**, not global |

Fluid coordinates are **not** golden-matched (RNG and velocity-init
conventions differ between engines).

### Performance

Same geometry, **20000** NVE steps, `OMP_NUM_THREADS=1`, no dump/thermo.

| Twin | \(T_{\mathrm{LAMMPS}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(T_{\mathrm{ATV}}/T_{\mathrm{LAMMPS}}\) | Caveat |
| ---- | --------------------------: | -----------------------: | ------------------------------------------: | ------ |
| `FixFreeze` + VV + LJ vs `fix setforce 0` + NVE | **0.0186** (1 rank, OMP=1) | **0.0740** | **3.98** | \(N=8\); not a throughput claim |

### Limitations

- **Type-only selection**; no region/id group predicates.
- **Superset vs pure setforce.** Position restore + multi-stage \(v\) zeroing
  is stricter than LAMMPS post_force alone; intermediate force arrays are not
  claimed bit-identical.
- **Single rank.** The comparison does not cover MPI.

## piston-electrode-pz — Piston electrode at constant normal pressure \(P_z\) {#piston-electrode-pz}

**Constant normal pressure** on a rigid electrode wall: one atom type is a
**rigid piston** free only along \(z\), with external force
\(F_{\mathrm{ext}}=\pm P_{\mathrm{target}}A\) so that
\(\langle P_z\rangle\to P_{\mathrm{target}}\). `cpu::md::PistonElectrode`
(`piston_electrode.h`; constructor `(type, P, Side)` with \(P\) in the run's
pressure unit, bar in metal units; optional `set_damping(tau)`) is a Component on
`cpu::md::MD`, orthogonal to the charge solve — a rigid electrode plate, not a
box barostat (`fix npt`), and not LAMMPS `fix wall/piston` (SHOCK package
shock kinematics).

### Method

With wall area \(A=L_x L_y\):

\[
F_z^{\mathrm{atoms}}=\sum_{i\in t} F_{z,i},\quad
F_{\mathrm{ext}}=\begin{cases}
-P_{\mathrm{target}} A & \text{Upper}\\
+P_{\mathrm{target}} A & \text{Lower}
\end{cases}
\]

\[
F_{\mathrm{net}}=F_z^{\mathrm{atoms}}+F_{\mathrm{ext}}(+F_{\mathrm{damp}}),\quad
F_{z,i}\leftarrow F_{\mathrm{net}}\,m_i/M,\quad F_{x,i}=F_{y,i}=0.
\]

Optional COM friction (equilibration aid, default off):

\[
F_{\mathrm{damp}}=-\frac{M\,v_{\mathrm{com},z}}{\tau_{\mathrm{damp}}\,\texttt{force\_to\_accel}}
\quad(\tau_{\mathrm{damp}}>0).
\]

Diagnostic pressure (atom forces only): `Side::Upper`
\(P_z=F_z^{\mathrm{atoms}}/A\), `Side::Lower` \(P_z=-F_z^{\mathrm{atoms}}/A\).
Rigid-body enforcement equalizes \(v_z\) (mass-weighted COM), zeros
\(v_x,v_y\), and restores in-plane / relative-\(z\) offsets snapshotted at
`build`. Default bindings:

| Phase | Order | Role |
| ----- | ----: | ---- |
| `md::Phase::post_force` | +900 | redistribute \(F_{\mathrm{net}}\) after physical forces; before `FixFreeze` (+1000) |
| `md::Phase::post_integrate` | 0 | rigid-body position/velocity enforcement |
| `md::Phase::final_integrate` | +200 | re-equalize \(v_z\), zero \(v_{xy}\) after second VV half-kick |

This matches MetalWalls `c8ad175d` (source-verified): one scalar velocity per
electrode, velocity Verlet on a rigid body (`piston_positions_update` /
`piston_velocities_update`), \(M\) the total electrode mass, \(A = L_x L_y\),
\(P_{\mathrm{sig}} = \text{dir}\times P\) (upper plate `dir = -1`), and the
`pressure` column `force_ions(3,1)/area`. Differences: ATV flips the lower
plate's displayed sign so both plates read positive under compression
(identical mechanics), the damping is an ATV extension, and the piston work
term of MetalWalls' Hamiltonian is not reported.

### System

| Species | type | role |
| --- | ---: | --- |
| Ar-like fluid | 1 | mobile LJ fluid (16 atoms, two layers) |
| lower wall | 2 | frozen (`FixFreeze`) at \(z=2\) Å — never freeze the piston type |
| upper wall | 3 | **piston** (`PistonElectrode::Side::Upper`) at \(z=8\) Å |

- Box: orthorhombic 10×10×20 Å (\(L_x=L_y=10\) Å, \(L_z=20\) Å) → \(A=100\) Å²
- Walls: \(2\times2\) atoms each, at \(x,y\in\{2.5,7.5\}\)
- Fluid: \(x=(i\%4+0.5)\cdot 2.5\), \(y=((i/4)\%2+0.5)\cdot 5\),
  \(z = 4.2\) for \(i<8\) else \(5.8\) (\(z_{\mathrm{lo}}+2.2\) /
  \(z_{\mathrm{hi}}-2.2\), repulsive contact)
- Pair: LJ \(\varepsilon=0.10\) eV, \(\sigma=3.0\) Å, \(r_c=4.5\) Å, skin 0.3 Å
  (MetalWalls rejects `lj rcut > min(a,b,c)/2`)
- NVT fluid: VelocityVerlet + NoseHoover \(T=300\) K, \(\tau_T=50\) fs,
  \(dt=0.5\) fs
- Piston: \(P_{\mathrm{target}}=\) the probe \(P_z\) at the compressed start;
  \(\tau_{\mathrm{damp}}=20\) fs
- Warm 400 + prod 600 steps; \(P_z\) chunk-sampled every 20 steps

### Code

```cpp
// Probe: P_target = 0 → last_P_z() = F_z^atoms / A on the initial geometry.
cpu::md::PistonElectrode probe(/*type=*/3, /*P=*/0.0,
                               cpu::md::PistonElectrode::Side::Upper);
{
    cpu::md::MD probe_sim;
    probe_sim.set_units("metal");
    probe_sim.set_evaluator(cpu::PairLJCut{0.10, 3.0, 4.5});
    probe_sim.set_neighbor(cpu::NeighborList<>{4.5, 0.3});
    probe_sim.set_integrator(cpu::md::VelocityVerlet{0.0005});
    probe_sim.on(md::Phase::post_force).add_ref(probe, +900);
    probe_sim.on(md::Phase::post_integrate).add_ref(probe, 0);
    probe_sim.on(md::Phase::final_integrate).add_ref(probe, +200);
    probe_sim.build();
    probe_sim.run(frame, 0);   // setup force evaluation = step-0 single point
}
const double P_pin = probe.last_P_z();  // [bar]

cpu::md::PistonElectrode piston(/*type=*/3, /*P [bar]=*/P_pin,
                                cpu::md::PistonElectrode::Side::Upper);
piston.set_damping(0.02);  // [ps], optional

cpu::md::MD sim;
sim.set_units("metal");
sim.set_evaluator(cpu::PairLJCut{0.10, 3.0, 4.5});
sim.set_neighbor(cpu::NeighborList<>{4.5, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});
sim.set_thermostat(cpu::md::NoseHoover{/*T [K]=*/300.0, /*tau_T [ps]=*/0.05, /*dt [ps]=*/0.0005});
sim.set_observer(cpu::md::InitVelocity{300.0, /*seed=*/42u});
sim.set_observer(cpu::md::FixFreeze{/*lower type=*/2});
sim.set_observer_ref(piston);
sim.build();
sim.run(frame, /*nsteps=*/1000);
// diagnostics: piston.last_P_z(), last_F_z_atoms(), last_F_net(), last_area()
```

### Reference

MetalWalls `c8ad175d` twin of this 24-atom system, step 0,
`electrode_forces.out`, electrode 2 (`Wup` = the piston), column 15
`fz_lennard_jones = +1.609547904622151` Ha/Bohr (`com_z = 15.11780900366263`
Bohr \(= 8.000\) Å):

\[
F_z = 1.609547904622151 \times 51.42206749896734 = 82.7662809943017\ \mathrm{eV/Å},
\qquad
P_z = F_z / A = 8.27662809943017\times10^{-1}\ \mathrm{eV/Å^3}
= 1.326062\times10^{6}\ \mathrm{bar}.
\]

The factor is 27.211386245988 eV/Ha ÷ 0.52917721067 Å/Bohr; the
energy/volume route (\(4.507193180712053\times10^{-3}\) Ha/Bohr³) gives the
same number, and a from-scratch min-image LJ sum gives 82.76628232744 eV/Å
(1.6e-8 relative, the CODATA drift). MetalWalls' piston exists only on a
constant-potential electrode, so its twin applies \(\Delta\psi = 0.5\) a.u.
to keep the CG solve well posed; the LJ column depends on geometry alone, and
electrode–electrode LJ (absent in MetalWalls) contributes exactly 0 here.

### Accuracy

| Quantity | Atomiverse check / pin | Reference / identity | Tol | Notes |
| -------- | --------------------: | ----------------: | --- | ----- |
| Probe \(P_z\) [eV/Å³] | **8.27662809943017e−01** | MetalWalls `c8ad175d` | rel ≤ **1e-6** | observed ≈ 1e-8 (unit round-trip) |
| Probe \(P_z\) [eV/Å³] | \(>10^{-8}\) and \(>0\) | compressive LJ on upper wall | — | compressed gap at \(z_{\mathrm{hi}}=8\) Å |
| \(\lvert\langle P_z\rangle-P_{\mathrm{target}}\rvert/P_{\mathrm{target}}\) | **≤ 0.10** | constant-\(P_z\) equilibration | **0.10** | \(P_{\mathrm{target}}=\) probe pin |
| Upper wall coplanar \(\Delta z\) [Å] | \(\le 10^{-9}\) | rigid piston | **1e-9** | all type-3 \(z\) equal |
| Upper \(\lvert v_x\rvert,\lvert v_y\rvert\) | \(\le 10^{-12}\) | \(z\)-only motion | **1e-12** | rigid in plane |
| Lower wall \(\Delta z\) [Å] | \(\le 10^{-10}\) | `FixFreeze` | **1e-10** | type 2 fixed |

Unit tests (`tests/cpu/dynamics/test_piston_electrode.cpp`) pin the static
identities: \(P_z=F_z^{\mathrm{atoms}}/A\) (e.g. \(F=4\) eV/Å, \(A=100\) →
\(P_z=0.04\) eV/Å³); \(F_{\mathrm{net}}=0\) when
\(P_{\mathrm{target}}=P_z^{\mathrm{atoms}}\) (\(\sim 10^{-12}\));
mass-weighted \(F_z\) share with \(F_x=F_y=0\); the lower-side sign; rigid
\(v_z\) equalization.

### Limitations

- **Small LJ parallel plate** (16 fluid + 8 wall atoms); not a production EDL
  cell.
- **Pair forces only.** No charge solve on the piston.
- **Compressed start.** The two fluid layers overlap at \(r/\sigma = 0.53\).
  The comparison with MetalWalls is the static force of step 0; MetalWalls
  cannot propagate this start.
- **Opposite wall frozen**, not a second piston.

## dipole-electrode-joint — Coupled PIM dipoles ⊕ electrode \(Q\) {#dipole-electrode-joint}

Joint self-consistent solve of constant-potential BO electrode charges \(Q\)
and **Polarizable Ion Model (PIM)** induced dipoles \(\boldsymbol{\mu}\) on
electrolyte sites: the electrode RHS includes the permanent electrolyte
potential **and** the potential of the induced dipoles; the PIM field includes
all charges (electrode \(Q\) + permanent \(q\)). `cpu::md::DipoleElectrodeJoint`
(`dipole_electrode_joint.h`; constructor `(eta, alpha_by_type)`) is a Component at `md::Phase::pre_force`
that writes electrode charges to `kAtom_charge` and exposes \(\boldsymbol{\mu}\)
via `last_mu()` (diagnostics `total_charge`, `last_joint_iters`,
`last_joint_converged`). It reuses the
`ConstPotBO` electrode kernels and the bulk `cpu::PimInducedDipole` Thole
kernels ([pim-induced-dipole-bulk](md-polarizable.md#pim-induced-dipole-bulk)).
LAMMPS has no joint twin (ELECTRODE is non-polarizable; Drude is a different
model).

### Fully periodic joint solve

Pass three additional arguments to solve for all electrode charges and
induced dipoles together in a conducting, three-dimensionally periodic
cell. The two-argument constructor retains the minimum-image iteration
described below. In periodic mode the component computes the complete
electrostatic energy, forces and configurational virial, including polarization
and applied work. Attach it once. Omit other charge writers, Coulomb
evaluators, induced-dipole models and charging-work components.

```python
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import DipoleElectrodeJoint, MD
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 12.0], [0.0, 0.0, 2.0], [0.0, 0.0, 18.0]])
for axis, coord in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, coord.copy())
atoms.insert("type_id", np.array([3, 4, 1, 2], dtype=np.uint32))
atoms.insert("charge", np.array([1.0, -1.0, 0.0, 0.0]))
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
frame.box = molpy.Box.ortho([10.0, 10.0, 20.0])
units.annotate(frame, "metal")
joint = DipoleElectrodeJoint(2.0, [0.0, 0.0, 0.0, 1.0, 1.5], 0.30, 25.0, 1e-21)
joint.add_electrode(1, 0.0)
joint.add_electrode(2, 1.0)
sim = MD(units="metal").set_integrator(VelocityVerlet(0.001))
sim.set_observer(joint)
sim.run(frame, 0)
print(joint.total_charge(1), joint.charging_work, frame.meta["energy"])
print(np.reshape(joint.last_mu, (-1, 3)))
```

For this cell the top charge is 0.0671786178108256 e, the work is
−0.0671786178108256 eV and the energy including work is −3.51657626469147 eV.
The Frame holds the solved charges and forces. `last_mu` is in e·Å, one row per
atom in ascending order of the atom tags. A Frame without a `tag` column gets
the tags 1, 2, … in its row order, so this is the order of the Frame. Group
indices follow registration order, starting at zero.
Subtract `joint.charging_work` from the energy to recover the electrostatic
contribution when this is the only evaluator.

Use a fixed orthorhombic box on one rank, with all axes periodic and
unchanged electrode membership. Electrode types require zero polarizability.
Supply isotropic polarizabilities in Å³ indexed by type. Zero disables a
dipole. Positive values must yield a positive definite constrained Hessian.
The dimensionless Thole parameter defaults to 0.39, with zero disabling
damping. This mode has no explicit image sum, and the electrodes always
neutralize the cell by compensating the permanent ion charge. The absolute net
charge is `neutrality_residual`. The maximum potential error relative to
the first site and maximum dipole stationarity error are
`charge_residual` and `dipole_residual` (V and V/Å in metal units).

The last three arguments are the split β in Å⁻¹, real image cutoff in Å,
and reciprocal Gaussian truncation factor. Choose a cutoff that converges
the Gaussian and damping tails as well as erfc(βr). Check convergence by
changing β and increasing both sums. This dense solve is intended for
small cells. Its work grows cubically with the number of charge and
dipole unknowns at fixed reciprocal grid.

### Joint solve with open z

The read-only `joint.boundary` property reports `Boundary.conducting` by
default for Ewald, `Boundary.slab` for open z, and `None` for the
two-argument finite-cell solver.

Choose `Boundary.slab` for a film that repeats in x and y. The box can
still wrap atoms along z. The electrostatics follows each atom's unwrapped
height \(z+H_{zz}i_z\), so changing the empty space above a film leaves
its energy unchanged. Supply the image counters when restarting a wrapped film.
Register a half neighbor list covering the real cutoff, including when the
cutoff exceeds a planar period.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
xyz = np.array([[6.0, 6.0, 2.0], [6.0, 6.0, 10.0], [7.2, 5.1, 5.0]])
for axis, values in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, values.copy())
atoms.insert("type_id", np.array([1, 2, 3], dtype=np.uint32))
atoms.insert("mass", np.ones(3))
atoms.insert("charge", np.array([0.0, 0.0, 0.3]))
frame["atoms"] = atoms
frame.box = molpy.Box.ortho([12.0, 12.0, 24.0])
atv.units.annotate(frame, "metal")
joint = atv.md.DipoleElectrodeJoint(
    1.5,
    [0.0, 0.0, 0.0, 0.8],
    1.4,
    5.0,
    1e-20,
    boundary=atv.md.DipoleElectrodeJoint.Boundary.slab,
)
assert joint.boundary == atv.md.DipoleElectrodeJoint.Boundary.slab
joint.add_electrode(1, -0.35)
joint.add_electrode(2, 0.60)
joint.set_thole(0.0)
sim = atv.md.MD(units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_observer(joint)
sim.run(frame, 0)
print(joint.total_charge(1), joint.charging_work, frame.meta["energy"])
```

The two plates neutralize the 0.3 e ion. The upper plate carries
−0.1042192775 e. The energy 0.1167557467 eV includes the applied work
\(-\sum_a\Psi_a Q_a=-0.0059916863\) eV once. Use this component alone
for electrostatics. Both Ewald choices have the same units, single-rank
and fixed orthorhombic cell requirements, and positive curvature condition.
The direct solve checks both stationarity errors against `tol`.
Rebuild the slab before its occupied height range grows by more than
\(1/\beta\) from the initial span. Converge the real cutoff for all
three tails (screening, Gaussian smearing and Thole damping) and decrease
the reciprocal truncation factor until charges and forces are stable.

The slab uses Parry's open-boundary Green function (Surface Science **49**
(1975) 433, correction **54** (1976) 195). For area \(A\), planar reciprocal
vector \(G\) and \(K=(G,t)\), the reciprocal energy is

\[
\frac{k_e}{A}\sum_G \int_{-\infty}^{\infty}
  \frac{\exp(-K^2/(4\beta^2))}{K^2}
  \left|\sum_j(q_j+i K\cdot\mu_j)\exp(iK\cdot r_j)\right|^2\,dt .
\]

The neutral constraint allows subtraction of one from each charge phase
at \(G=0\). This removes cancellation near zero frequency. The normal
integral uses Gaussian quadrature with the phases cached separately in
the plane and along z. For \(d\) unknowns and \(M\) wave samples the matrix
costs \(O(Md^2)\) after forming the coefficients. Eliminating one charge
leaves a Cholesky solve of cost \(O(d^3)\). Stationarity allows forces
and the configurational virial to hold the solved charges and moments fixed.
No z replicas or background charge enter the sum.

### Minimum-image iteration

\[
A Q = \Psi - \Phi^{\mathrm{perm}} - \Phi^{\mu},\quad
\Phi_i^{\mu} = k_e\sum_j\frac{\boldsymbol{\mu}_j\cdot\mathbf{r}_{ij}}{r_{ij}^3},
\qquad
\boldsymbol{\mu}_i = \alpha_i\mathbf{E}_i^{\mathrm{tot}}(q_{\mathrm{all}},\boldsymbol{\mu}).
\]

Outer alternating solve: rebuild the electrode RHS with the current
\(\boldsymbol{\mu}\), solve \(Q\) (optional electroneutrality projector), write
electrode charges, run the inner Thole-damped PIM SCC for \(\boldsymbol{\mu}\),
until both \(\max|\Delta Q|\) [e] and \(\max|\Delta\mu|\) [e·Å] fall below
`tol`. These are absolute changes. The inner dipole iteration uses the same
tolerance unless you pass `dipole_tol` to `set_convergence`.

#### Moving electrodes in Python

The two-argument constructor assumes fixed electrodes and reuses the
elastance matrix \(A\). If the electrodes move, call
`joint.set_rebuild_matrix_every_step(True)` before attaching the observer.
Read the setting with `joint.rebuild_matrix_every_step`. The periodic
constructor always rebuilds, regardless of this setting.

Here the walls drift apart at 1 Å/ps each. A zero external field keeps
their velocities constant. The minimum-image observer writes charges
before force evaluation and supplies no forces of its own.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(3, 20.0))
    atoms.insert("v" + axis, np.zeros(3))
atoms.insert("z", np.array([18.0, 22.0, 20.0]))
atoms.insert("vz", np.array([-1.0, 1.0, 0.0]))
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 3], dtype=np.uint32))
atoms.insert("mass", np.ones(3))
atoms.insert("charge", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
atv.units.annotate(frame, "metal")

joint = atv.md.DipoleElectrodeJoint(1.0, [0.0, 0.0, 0.0, 1.0])
joint.add_electrode(1, -0.5)
joint.add_electrode(2, 0.5)
joint.set_rebuild_matrix_every_step(True)
joint.set_convergence(1e-14)
joint.set_max_iter(100)
sim = atv.md.MD(units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.25))
sim.set_neighbor(atv.neighbor.NeighborList(8.0, 0.5))
sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
sim.set_observer(joint)
for steps in (0, 1, 1, 2):
    sim.run(frame, steps)
    print(joint.total_charge(1), joint.last_mu[-1])
```

As the separation increases from 4 to 6 Å, the upper charge falls from
0.082107 to 0.057249 e. The last dipole component belongs to the central
site (tag 3). With half-separation \(r\), neutrality gives charges
\((-q,q)\) and \(\mu_z=-2\alpha q/r^2\). Substitution into the electrode
potential difference \(V\) gives

\[
q = \frac{V}{2(a-b-2k_e\alpha/r^4)},\qquad
a=k_e\eta\sqrt{2/\pi},\qquad
b=\frac{k_e\operatorname{erf}(\sqrt{2}\eta r)}{2r}.
\]

In minimum-image mode, `dipole_residual` is the largest absolute dipole
component change in the last outer iteration. With neutrality enabled,
`charge_residual` reports the largest absolute potential error **before
removing the common potential offset**. Changing the voltages above to
0 and 1 V leaves the charges and dipoles unchanged and gives a residual
of 0.5 V even at convergence. The periodic solve reports the projected
potential error and the dipole stationarity error.

### System

| Item | Setting |
| ---- | ------- |
| Geometry | 4 sites: bot/top electrode (types 1,2), IL cation/anion (types 3,4) |
| Positions \((x,y,z)\) [Å] | bot \((0,0,2)\), top \((0,0,18)\), cation \((0,0,8)\), anion \((0,0,12)\) |
| Permanent \(q\) [e] | electrodes solved; cation \(+1\), anion \(-1\) |
| \(\alpha\) [Å³] | electrodes 0; type 3 → 1.0; type 4 → 1.5 (`alpha_by_type={0,0,0,1.0,1.5}`) |
| Box | orthorhombic \(L_x=L_y=10\) Å, \(L_z=20\) Å |
| Applied \(\Psi\) | \(\Psi_{\mathrm{bot}}=0\) V, \(\Psi_{\mathrm{top}}=1\) V |
| Gaussian width | \(\eta = 2.0\) Å⁻¹ |
| Neutrality | on |
| Image range | 0 (min-image) |
| Thole \(a\) | 0.39 |
| Outer / inner | `tol` 1e-12 for both (inner in e·Å); budgets 100 / 200 |

### Code

```cpp
cpu::Frame frame(4);
const double z[4]  = {2.0, 18.0, 8.0, 12.0};
const double q0[4] = {0.0, 0.0, 1.0, -1.0};
const int typ[4]   = {1, 2, 3, 4};
for (int i = 0; i < 4; ++i) {
    frame.span(kAtom_z)[i] = z[i];           // x = y = 0
    frame.span(kAtom_charge)[i] = q0[i];
    frame.span(kAtom_type)[i] = typ[i];
    frame.span(kAtom_mass)[i] = (typ[i] < 3) ? 12.0 : 1.0;
    frame.span(kAtom_tag)[i] = i + 1;
}
frame.box = cpu::Box::orthorhombic(10.0, 10.0, 20.0);

cpu::md::DipoleElectrodeJoint joint(
    /*eta [1/Å]=*/2.0, /*alpha_by_type=*/{0.0, 0.0, 0.0, 1.0, 1.5});
joint.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
joint.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
joint.set_thole(0.39);
joint.set_convergence(1e-12);  // the dipole solve uses the same tolerance
joint.set_max_iter(100);       // and twice as many iterations

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/8.0, /*skin=*/0.5});
sim.set_evaluator(cpu::PairCoulCut{/*cutoff=*/8.0});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0001});
sim.set_observer_ref(joint);   // pre_force @ -50
sim.build();
sim.run(frame, /*nsteps=*/1);

const double q_top = joint.total_charge(1);  // [e]
const auto mu = joint.last_mu();             // packed xyz [e·Å], one triple per
                                             // atom in ascending order of the tags
```

### Pins and their provenance

The pins of the minimum-image iteration are **ATV's own algebra**, not
MetalWalls output: MetalWalls has no minimum-image electrostatics (only
`num_pbc` 2 or 3) and no Thole damping (Tang–Toennies on charge–dipole only,
run undamped here). Against a MetalWalls `c8ad175d` run
(`dipoles_and_electrodes`, `cg 1.0e-13 5000`, Jacobi preconditioner,
`num_pbc 3`) the pins differ:

| Observable | ATV pin | MW `num_pbc 3` | (pin − MW)/\|MW\| |
| --- | --- | --- | --- |
| \(Q_{\mathrm{top}}\) joint | +7.3285008958883610e−02 | +6.7072614574458830e−02 | **+9.26 %** |
| \(Q_{\mathrm{top}}\), \(\alpha=0\) | +7.5339627935767609e−02 | +6.9135349400319443e−02 | **+8.97 %** |
| \(\mu_{\mathrm{cat},z}\) [e·Å] | +5.8951916148990660e−02 | +7.0207488022e−02 | **−16.03 %** |
| \(\mu_{\mathrm{an},z}\) [e·Å] | +8.7432701391015569e−02 | +1.0360432203e−01 | **−15.61 %** |

The gap is the min-image truncation of a conditionally convergent lattice sum
(plus the damping-model difference for \(\mu\)). The fully periodic solve with
`set_thole(0)` reproduces the MetalWalls column: \(Q_{\mathrm{top}} =\)
6.7072614563e−02 e (joint) and 6.9135349389e−02 e (\(\alpha=0\)), both within
2e-10 relative. Under `num_pbc 2` MetalWalls gives 1.302179493406125e−01
(joint) and 1.362412229597930e−01 (\(\alpha=0\)). References for the form:
Coretti et al., *J. Chem. Phys.* (2022) (MetalWalls `dipoles_and_electrodes`);
Thole, *Chem. Phys.* **59**, 341 (1981).

### Accuracy

| Quantity | Atomiverse / pin | Pin | Tol | Notes |
| -------- | ---------------: | --: | --- | ----- |
| \(Q_{\mathrm{bot}}\) [e] | **−7.3285008958883610e−02** | ATV min-image | rel \(\le 10^{-6}\) | joint \(\alpha>0\) |
| \(Q_{\mathrm{top}}\) [e] | **+7.3285008958883610e−02** | same | rel \(\le 10^{-6}\) | opposite under neutrality |
| \(\lvert\sum Q\rvert\) [e] | 0 | 0 | \(\le 10^{-10}\) | electroneutrality |
| \(\mu_{\mathrm{cation},z}\) [e·Å] | **+5.8951916148990660e−02** | same | \(\lvert\Delta\mu_z\rvert\le 10^{-8}\) | collinear \(z\) geometry |
| \(\mu_{\mathrm{anion},z}\) [e·Å] | **+8.7432701391015569e−02** | same | \(\lvert\Delta\mu_z\rvert\le 10^{-8}\) | packed in `last_mu()` |
| \(\mu_{*,x}\), \(\mu_{*,y}\) [e·Å] | 0 | 0 | \(\lvert\mu\rvert < 10^{-10}\) | transverse |
| \(\alpha=0\) \(Q_{\mathrm{top}}\) [e] | **+7.5339627935767609e−02** | same | rel \(\le 10^{-6}\) | reduction |
| \(\alpha=0\) vs `ConstPotBO` | \(\lvert\Delta Q\rvert\le 10^{-10}\) | parity | absolute | joint degenerates to BO |
| Coupling \(\lvert Q_{\mathrm{top}}-Q_{\alpha=0}\rvert/\lvert Q_{\alpha=0}\rvert\) | \(\ge 10^{-6}\) | expected shift | lower bound | induced \(\mu\) moves \(Q\) |
| Electrolyte \(q\) | unchanged \(\{+1,-1\}\) | fixed | exact write-back | only electrode rows rewritten |
| MD-bound \(Q_{\mathrm{top}}\) | same joint pin | same | rel \(\le 10^{-6}\) | one-step MD path |

### Minimum-image limitations

- **Min-image elastance and PIM field.** ~9 % on \(Q\) and ~16 % on \(\mu\)
  versus Ewald for this cell; a nonzero image range adds only a bare real-space
  \(xy\) image sum to \(A\) and \(b\) and does not touch the PIM field.
- **Four-site collinear parallel plate**; the cation–top and anion–bottom
  separations sit exactly on the \(L_z/2\) minimum-image tie.
- **All-pairs joint iteration**; it does not use the neighbor list.
- **Isotropic \(\alpha\) by type.** Electrode types keep \(\alpha=0\); no
  anisotropic polarizability, no Drude oscillators.
