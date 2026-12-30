# Charges and Multipoles

Status tables: [Multiscale roadmap](../roadmap/multiscale.md).

A converged electronic state contains more than its total energy. Molecular
multipoles characterize its charge distribution, while atomic population
schemes divide that distribution according to a convention. The distinction
matters whenever numbers are compared across programs or interpreted chemically.

**Learning goals.** Evaluate a one-electron observable, test origin and
rotation conventions, and distinguish molecular moments from atomic partitions.

**Before you begin.** Density matrices in [Hartree–Fock Theory](ch02-rhf.md).

## Expectation values and origins

For a one-electron operator with matrix $O$, a consistent spin-summed
density gives electronic expectation $\operatorname{Tr}(PO)$. Nuclear
contributions must be added when the observable includes them. A
two-electron observable generally requires more than this one-particle density.

In atomic units the molecular dipole is

$$\boldsymbol\mu=\sum_A Z_A\mathbf R_A-
\operatorname{Tr}(P\mathbf r).$$

The minus sign accounts for electron charge. If the new origin is shifted
by $\mathbf d$, then $\boldsymbol\mu'=\boldsymbol\mu-Q\mathbf d$.
A neutral molecule has an origin-independent dipole; a charged one does not.
Higher multipoles can depend on lower moments under translation, so a
neutral molecule's quadrupole can still depend on origin. State the tensor
definition, axes, origin, and units before comparing components.

## Population is a choice of partition

Mulliken populations use overlap-weighted AO density; Löwdin populations
use an orthogonalized representation. Real-space partitions and potential
fits answer other questions. Individual atomic charges are not unique
quantum observables. A charge sum can be conserved even when two legitimate
schemes assign different values to an oxygen atom.

Basis and fitting choices can strongly affect these partitions. Numerical
precision in a printed charge is not evidence that an atom-by-atom electron
count has been uniquely measured.

## Practice plan

For neutral water, converge the density and evaluate the actual observer;
constructing an observer alone does not perform a measurement. Translate
the molecule and check dipole invariance, then rotate it and check that its
components rotate while its magnitude is unchanged.

Use a small molecular ion to test the predicted origin shift, and compare
supported population schemes at a common geometry and basis. Keep the
charge sum, molecular dipole, and individual populations distinct in the report.

> **Build flag.** The molecular examples in this chapter need a CPU build with
> `-DATV_BUILD_HF=ON`.

## Multipole moments

### Theory

The quadrupole is traceless (Buckingham):

\[
\Theta_{ab}=\tfrac12\sum q\,(3r_ar_b-r^2\delta_{ab}).
\]

This engine uses the **centre of nuclear charge** (`kMultipoleOrigin`).

### Practice

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};
cpu::MultipoleObserver obs{rhf.result_handle()};
cpu::Evaluate eval;
eval.set_units("metal");
eval.on(evaluate::Phase::evaluate).add_ref(rhf);
eval.on(evaluate::Phase::finalize).add_ref(obs);
eval.build();
eval.run(frame);
const auto mu = frame.meta.get(kDipole);             // e Å
const auto theta = frame.meta.get(kQuadrupole);      // e Å², xx xy xz yy yz zz
const auto origin = frame.meta.get(kMultipoleOrigin); // Å
```

In Python, request both moments from one all-electron RHF evaluator.
The driver keeps the method alive. It clears previous moments on each call
and publishes new values only after convergence. Ghost centres, explicit
ECPs and bases with default ECPs are unsupported.
RHF and the observer treat the molecule in open space, whatever the cell. The
image flags `ix`, `iy`, `iz` join a molecule that a run wrapped across a face.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

rhf = atv.scf.RHF("6-31G*", tol=1e-12, max_iter=200)
driver = atv.Evaluate(units="metal").set_evaluator(rhf, multipoles=True)
driver.run(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
print(frame.meta["multipole_origin"])  # Å
print(frame.meta["dipole"])  # e Å, x y z
print(frame.meta["quadrupole"])  # e Å², xx xy xz yy yz zz
```

### Results

| System | Quantity | Engine | PySCF 2.14.0 | Tol. |
|---|---|---:|---:|---|
| H₂O RHF/6-31G* | \(\mu_z\) / a.u. | −0.87578587 | −0.87578587 | \(10^{-6}\) |

HF overestimates the water dipole vs experiment (~2.23 D vs ~1.85 D)—method
error. See the [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/REFERENCE.md).

---

## Atomic charges

### Theory

Atomic charges are conventions, not observables.

| Method | Idea |
|---|---|
| Mulliken | Split overlap populations |
| Löwdin | Symmetrically orthogonalise, then partition |
| Hirshfeld | Divide a sampled density in proportion to neutral Gaussian densities |
| MK / CHELPG | Fit exterior electrostatic potential (ESP) |

Löwdin uses unit-normalised AOs here so Cartesian d/f norms cancel. ESP
fitting is ill-conditioned for buried atoms; the CPU solver uses an SVD for rank-deficient
fits. The CUDA solver obtains the same minimum-norm solution from the
eigenvectors of the symmetric constrained system.

### Ordinary Löwdin populations in Python

After a converged `RHF` or `UHF` calculation, use the same Frame with
unchanged species and positions. Both methods read the retained density
without running SCF again or changing the Frame. A failed or unconverged
`calc_energy` or `calc_forces` call makes the populations unavailable until the next
successful solve.

For an effective core potential (ECP), `lowdin_charge` subtracts the
valence population from the effective nuclear charge. For example, gold
with def2-ECP contributes 19 positive charges after removal of 60 core
electrons. Changing `ecp` affects the next solve only.

For the OH doublet, the charges sum to zero and the spin populations
sum to one electron.

```python
import molpy
import numpy as np
from atomiverse.scf import UHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.96966]))
frame["atoms"] = atoms

hf = UHF("STO-3G", 5, 4, tol=1e-12, max_iter=200)
hf.set_convergence(hf.tol, residual=1e-12)
hf.calc_energy(frame)
print(hf.lowdin_charge(frame))  # [-0.10959715, 0.10959715] e
print(hf.lowdin_spin(frame))  # [1.05591487, -0.05591487] electrons
```

Each call returns an independent one-dimensional NumPy float64 array in
Frame atom order. Charges use the Frame charge unit. Spin counts α minus β
electrons and vanishes exactly for RHF. Ordinary Löwdin analysis applies
one symmetric orthogonalisation to all unit-normalised orbitals together.
PySCF's meta-Löwdin partition treats core, valence and other orbitals in
separate groups and can give different populations.

### Practice

```cpp
auto q = cpu::lowdin_charge(rhf.result_handle(), frame);

cpu::MKCharges mk;
auto q_mk = mk.fit(rhf.result_handle(), frame);

cpu::ChelpgCharges chelpg;
auto q_chelpg = chelpg.fit(rhf.result_handle(), frame);
```

In Python, run all-electron RHF once and reuse the converged density for
both fits. MK samples nested shells around each atom. CHELPG samples a
cubic lattice. The two grids give slightly different hydrogen charges even
for symmetric water.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = scf.RHF("6-31G*", tol=1e-12, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-11)
rhf.calc_energy(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")

for model in (scf.MKCharges(), scf.ChelpgCharges()):
    print(len(model.grid(frame)), model.fit(rhf, frame))
```

The two lines give 364 and 8,485 probes, respectively, followed by the
oxygen and two hydrogen charges in Frame order. With electronic units,
`grid(frame)` returns coordinates in Å and `fit(rhf, frame)` returns charges
in e. Both use the Frame's units. Grid generation needs no RHF result.
Both methods raise `ValueError` for nonfinite coordinates or elements
without a tabulated Bondi radius.

Keep the geometry, species and atom order unchanged between the solve
and the fit. The fit does not check that they match the density. Rerun RHF
after any change. A failed or unconverged run makes the fit unavailable.

With a CUDA build and `-DATV_BUILD_HF=ON`, pass the RHF method itself to `fit`. The method
runs once and evaluates the potential from the density on the device.
This C++20 example fits neutral H₂ and prints both charges in units of e.

```cpp
#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <iostream>

int main() {
    ATV::cpu::Frame frame(2);
    frame.box = ATV::cpu::Box::cubic(20.0);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 0.0;
        frame.span(ATV::kAtom_y)[i] = 0.0;
        frame.span(ATV::kAtom_z)[i] = 0.74 * i;
    }
    ATV::cuda::scf::RHF method{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, 200};
    ATV::cuda::MKCharges mk;
    for (double q : mk.fit(method, frame))
        std::cout << q << '\n';
}
```

On CUDA, `grid(frame)` returns the ordered probes in Frame length units.
The molecular fit generates and filters probes on the device and keeps
them there. Its dense design matrix requires eight bytes per retained
probe per atom, in addition to the RHF and solver workspaces.

Use `ATV::cuda::ChelpgCharges` for a Cartesian probe grid. Both CUDA fits
require restricted HF. The CUDA s/p integral build shares Gaussian products
within a thread block. The full four-index tensor still needs storage proportional
to the fourth power of the number of atomic orbitals. In addition to the configured convergence criteria,
the orbital gradient norm must reach `1e-11` or less within the iteration budget.

After a successful fit, `method.energy()` (Hartree) and `method.iterations()`
describe the RHF calculation used for the fit. The fit clears the method’s
previous Löwdin populations and standalone RHF reference without retaining
replacements. Even if you enabled `set_lowdin()`, `method.result_handle()`
throws after fitting. Run `method.calc_energy(frame)` separately after the fit to
retain a reference. To obtain populations too, use
`method.set_lowdin()` before `method.calc_energy(frame)` and then call `method.result_handle()`.

For an external potential, evaluate one sample
per point in the order returned by `auto points = mk.grid(frame)`, then call
`mk.fit_potential(samples, points, frame, 0.0)` for a neutral molecule.
This skips RHF. With an unannotated Frame, use Å and Hartree/e.
The dense design matrix needs eight device bytes per probe per atom,
in addition to the solver workspace.

### Results

H₂O RHF/6-31G* (oxygen charge / \(e\)):

| Method | Engine | PySCF | Tol. |
|---|---:|---:|---|
| Löwdin | −0.7284 | −0.7284 | \(10^{-6}\) |
| MK | −0.8071 | −0.8071 | \(10^{-3}\) |
| CHELPG | −0.8050 | −0.8050 | \(10^{-3}\) |

The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/properties/REFERENCE.md) has the geometry and the PySCF input.

### Restrained ESP charges from samples

Use `RESPCharges` when you have an electrostatic potential and want to
limit large fitted charges on poorly sampled atoms. In atomic units, set
\(A_{ki}=1/|r_k-R_i|\). The hyperbolic RESP objective is

\[
\tfrac12\|Aq-V\|_2^2 + \sum_i a_i(\sqrt{q_i^2+0.01}-0.1)
\quad\text{subject to}\quad \sum_i q_i=Q.
\]

The default weight is 0.0005 on heavy atoms and zero on hydrogen.
Set `ihfree=False` to restrain all atoms or `qwt=0` for ordinary ESP.
The width is fixed at 0.1 e. Use `fit_potential` for one molecule
with independent sites and `fit_two_stage` for stage-specific constraints.

This two-site example uses synthetic samples. The `electron` unit style
takes positions in bohr, potentials in **volts** and charges in e.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electron"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 1.8]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
frame["atoms"] = atoms
probes = [[-3.0, 0.0, 0.0], [4.8, 0.0, 0.0]]
q = atv.scf.RESPCharges().fit_potential([-1.1, 1.1], probes, frame, q_tot=0.0)
print(q)
```

The fit returns a list in atom order and leaves the Frame unchanged.
Use the Frame's length, potential and charge units. Declare `units_style` in Python.
An unannotated C++ Frame uses Å, Hartree/e and e. In C++ include
`atomiverse/cpu/observe/resp_charges.h` and call
`ATV::cpu::RESPCharges{}.fit_potential(values, probes, frame, total)`.
Optional trailing potential and grid units override the sample units.
In a restrained fit, the probes and total charge must uniquely determine
the exempt hydrogen charges for fixed heavy-atom charges. For example,
four exempt hydrogens require at least three independent probes. A singular
restrained system or failure to converge in 24 updates raises a runtime error.
The C++ header `atomiverse/cpu/observe/resp_charges.h` is installed with
`ATV_BUILD_HF=ON`.

#### Two stages with equivalent and frozen sites

Use `fit_two_stage` for one molecule and one set of samples. This example
first fits three independent charges, then freezes oxygen and ties the
two hydrogens. The unequal first-stage hydrogen charges show why the
second stage can change the fit even when both stages use the same probes.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"  # Å, volts and e
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.76, -0.76]))
atoms.insert("z", np.array([0.0, 0.59, 0.59]))
frame["atoms"] = atoms
resp = molpy.Block()
resp.insert("group_1", np.array([0, 0, 0], dtype=np.int32))
resp.insert("frozen_1", np.array([0, 0, 0], dtype=np.int32))
resp.insert("group_2", np.array([0, 7, 7], dtype=np.int32))
resp.insert("frozen_2", np.array([1, 0, 0], dtype=np.int32))
frame["resp"] = resp

grid = [[0.0, 2.0, 0.6], [0.0, -2.0, 0.6], [0.0, 0.0, -2.0]]
values = [1.22, 1.31, -1.58]
first, second = atv.scf.RESPCharges().fit_two_stage(values, grid, frame, q_tot=0.0)
assert second[0] == round(first[0], 6)
assert second[1] == second[2]
```

Supply the four scalar int32 columns in atom order and permute their rows
whenever you permute atoms. In each stage, zero means an independent site.
Equal positive labels share a charge. A freeze flag of 1 holds a site at
its starting charge and 0 lets it vary. All members of a group must agree
on freezing and, if fixed, on their charge. Fully frozen charges must
already sum to the requested total within 10⁻¹⁰ e.

Stage one starts from `atoms.charge` if supplied and zero otherwise.
Supply the column explicitly to freeze any site in stage one. Stage two
starts from the first fit rounded to six decimal places in e, including
sites that remain free. Both returned lists retain full precision in Frame
charge units. The constructor sets the first weight and the hydrogen
exemption for both stages. Pass `second_qwt` to change the second weight
(default 0.001). Hydrogen exemption affects only the restraint.
No chemical equivalences are inferred. Multiple molecules and joint fits
over conformers are outside this interface.

The weight rule applies separately to `qwt` and `second_qwt`, even when
all group labels are zero. A zero weight gives an unrestrained ESP fit
subject to the stage constraints. For \(0 < w \le 10^{-11}\) in atomic
units, the stage stops after the initial harmonic solve. Each restrained
site contributes \(w(q_i-q_i^{\mathrm{start}})^2/2\), so sites the probes
cannot distinguish can retain unequal starting charges. Above this cutoff,
the stage iterates to minimize the hyperbolic objective above, following
[Bayly et al. (1993)](https://doi.org/10.1021/j100142a004).
The independent single-stage `fit_potential` uses hyperbolic updates for
any positive weight on a restrained site and ignores `atoms.charge`.
In Python, pass a Frame without the `resp` block to `fit_potential`.

To impose the constraints, write \(q=P x+f\)
with one variable per free group and fixed contributions \(f\). The fit
forms \(G=A^T A\) and \(b=A^T V\) once, then uses \(P^T G P\) and
\(P^T(b-G f)\) in each stage. The charge constraint counts every atom
in its group. Each update solves a dense system of order the number of
free groups plus one. Unrestrained free groups must be independently
determined by the probes and the charge constraint.

### QEq charges at fixed geometry

Use QEq when you have force-field electronegativities and hardnesses
and want partial charges without an electronic density. Register each
`atoms.type_id` explicitly. Atoms of the same element can have different
types. This example uses illustrative parameters in metal units (Å, eV, e).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 2.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
frame["atoms"] = atoms

model = atv.md.QEq(cutoff=2.0, qtot=0.25)
model.set_type(1, chi=50.0, eta=120.0)
model.set_type(2, chi=70.0, eta=140.0)
model.run(frame, units="metal")
print(model.charges, model.net_charge, model.qeq_energy)
print(model.pcg_iterations)
print(np.asarray(frame["atoms"]["charge"]))
```

To run this example on one CUDA device, change the constructor to
`atv.md.QEq(cutoff=2.0, qtot=0.25, device="cuda")`. The default is
`device="cpu"`. Both accept a fixed geometry without an MD driver.
For a separate charge-only Evaluate pass, replace `model.run(frame, units="metal")`
with `atv.Evaluate(device="cuda", units="metal").set_evaluator(model).run(frame)`
for the CUDA model. Use `device="cpu"` for the CPU model. This replaces
existing charges or adds the charge column. Read the objective from
`model.qeq_energy` and run force evaluators in a separate pass.

The CUDA population solve uses double precision in all three MD precision
modes. Its sparse path requires a fully periodic orthorhombic box.
For open or skew cells, allow space on the device for a dense matrix.

The target defaults to zero. Supply `chi` in energy per charge and
positive `eta` in energy per charge squared. The off-diagonal interaction
is the Coulomb constant divided by minimum-image distance through the
inclusive cutoff and zero beyond it. When Frame and run units differ,
QEq finds the minimum-image displacement in Frame units and converts it
to run units before checking the cutoff. The complete hardness matrix must
be positive definite. Avoid coincident sites. On the CPU, `run` finds the pairs
with a cell list. More than 16 atoms, each with a sum of off-diagonal
couplings of at most 90% of its hardness, use a sparse iterative solve. Other
systems use dense Cholesky (quadratic storage, cubic time). Under `MD` or
`Minimize` the CPU model walks the neighbor list of the driver, which must
cover the cutoff, and always solves iteratively.
Read `model.pcg_iterations` for the number of conjugate-gradient updates
for the electronegativity and charge-constraint equations, in that order.
A direct solve reports two zeros. The counts reset on each solve.

Each call replaces only `atoms.charge` in the Frame's units and row
order. The model reports charges and the full minimized energy in the
run units, including electronegativity and hardness contributions.
Omitting `units` selects `atv.units.units_style()`. Repeat the call after editing
the geometry. A zero-row Frame clears the population and energy when
the target is zero. A nonzero target requires at least one site.
The call evaluates neither forces nor an MD step.

### Neutral shielded QEq

For a reactive charge model, give every type a positive `gamma` in inverse
run length. In metal units the columns are type, χ (eV/e), η (eV/e²) and
γ (Å⁻¹). Use the full hardness diagonal. Double the hardness entry from a
reactive force-field file once, or use the full value from a standalone
charge table directly.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(32)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2, 2], dtype=np.uint64))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("x", np.array([16.05, 16.03, 15.94]))
atoms.insert("y", np.array([16.02, 16.80, 15.28]))
atoms.insert("z", np.array([16.11, 15.53, 15.49]))
for axis in "xyz":
    atoms.insert("v" + axis, np.zeros(3))
frame["atoms"] = atoms

model = atv.md.QEq(10.0)
model.set_type(1, chi=8.5, eta=17.9978, gamma=1.0503)
model.set_type(2, chi=5.32, eta=14.8732, gamma=1.0206)
model.run(frame, units="metal")
print(frame["atoms"]["charge"])  # approximately -0.511784, 0.255748, 0.256036 e

# Keep the geometry fixed with zero acceleration for this example.
sim = atv.md.MD(units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(10.0, 2.0))
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.00025))
sim.set_evaluator(atv.md.FixGravity(0, 0, 0, 1))
sim.set_observer(model)
sim.run(frame, 1)
print(model.qeq_energy)  # eV
```

The solve includes every atom on one process and enforces zero total
charge even if the initial charges sum to a nonzero value. There is no
external field. The taper starts at zero radius. For $x=r/r_c$ up to
one, the nearest-image matrix element in metal units is

$$
H_{ij}=14.4\,\frac{(1-x)^4(1+4x+10x^2+20x^3)}
{\left[r^3+(\gamma_i\gamma_j)^{-3/2}\right]^{1/3}}.
$$

Beyond the cutoff it vanishes. The coefficient is in eV Å/e², so reduced
units require physical reference scales. Paired Jacobi-preconditioned
conjugate gradients solve the two charge equations at every system size.
Each residual must satisfy $\sqrt{r^T D^{-1}r}\le10^{-12}\|b\|_2$ in
eV and e, with $D$ the diagonal hardness. A breakdown or failed residual
check after 499 updates raises an error before writing charges.
See [Aktulga et al. (2012)](https://doi.org/10.1016/j.parco.2011.08.005).

In MD supply an initial charge column and a half list covering the cutoff.
The observer refreshes charges before the first force and each subsequent
force evaluation. Use a separate model for standalone calls during a live
trajectory. QEq supplies charges and its minimized objective. Choose force
evaluators separately for the desired interactions. The example includes
no reactive forces.

### Hirshfeld charges from a density grid

Two hydrogen atoms share one electron equally by symmetry. The single sample represents
a voxel of one cubic bohr at the midpoint, so each charge is +0.5 e.

With `ATV_BUILD_HF=ON`, pass a molpy Frame and a C-contiguous NumPy
`float64` array of shape `(nx, ny, nz)` to
`atv.scf.hirshfeld_charge(frame, rho, origin, lengths, beta)`.
The Frame must declare `units_style` and supply `x`, `y`, `z` and
`atomic_number`. The function returns a new one-dimensional array in
Frame order and charge units. It leaves the Frame unchanged.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.array([-bohr, bohr]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
frame["atoms"] = atoms

rho = np.ones((1, 1, 1))  # e/bohr³
q = atv.scf.hirshfeld_charge(frame, rho, (0, 0, 0), (bohr, bohr, bohr), beta=[0, 1])
np.testing.assert_allclose(q, [0.5, 0.5], rtol=0, atol=1e-10)
```

The grid is nonperiodic, independent of the Frame box. For each
species supply a positive finite `beta[Z]` in bohr⁻². Index zero is
unused. The [Hirshfeld partition](https://doi.org/10.1007/BF00549096)
assigns each atom the fraction of the density contributed by its neutral
Gaussian in the sum of proatom densities.

CMake installs the Hirshfeld headers only with `ATV_BUILD_HF=ON`. The CUDA
header also requires a GPU build. Link this C++20 example to `atomiverse`.

```cpp
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/hirshfeld.h"
#include <iostream>

int main() {
    using namespace ATV;
    constexpr double b = units::kBohrInAngstrom;
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = (2 * i - 1) * b;
    }
    cpu::DensityGrid grid{1, 1, 1, 0, 0, 0, b, b, b, {1}};
    constexpr double beta[] = {0, 1};
    for (double q : cpu::hirshfeld_charge(frame, grid, beta))
        std::cout << q << '\n';
}
```

For the device call, include `atomiverse/cuda/observe/hirshfeld.cuh` and
use `ATV::cuda::hirshfeld_charge` with the same arguments. Both return
charges in local Frame order and Frame charge units. Unannotated C++ Frames
use Å and e. Supply all atoms of one molecule.

For a molecular calculation supply finite, nonnegative spin-summed
samples in e/bohr³, with z varying fastest. Each axis starts at its
origin and advances by length divided by sample count, excluding the
upper endpoint. Grid origins and lengths always use Å. Refine spacing
and padding independently until the charges stabilize. The partition
preserves the sampled electron count without rescaling. A single
Gaussian per neutral atom limits the reference shapes. The result is
a net charge, distinct from a GPW volume ratio.

---

### Natural populations from Python

Call `npa(frame)` on a molecular RHF or UHF method to solve for the
orbitals and partition the electrons in one call. Use an all-electron
basis through f without ghost centers. For the OH doublet the atomic
spin populations sum to one electron.

```python
import molpy
import numpy as np
from atomiverse.scf import UHF

frame = molpy.Frame()
frame.box = molpy.Box.cube(40.0)
frame.meta["units_style"] = "electronic"
frame["atoms"] = molpy.Block(
    dict(
        x=np.zeros(2),
        y=np.zeros(2),
        z=np.array([0.0, 0.96966]),
        mass=np.array([15.999, 1.008]),
        atomic_number=np.array([8, 1], dtype=np.uint32),
    )
)
hf = UHF("STO-3G", 5, 4, tol=1e-12)
hf.npa(frame)
atoms = frame["atoms"]
p, m = atoms["npa_population"], atoms["npa_spin"]
alpha, beta = (p + m) / 2, (p - m) / 2
print(alpha, beta, atoms["npa_charge"])
assert abs(m.sum() - 1) < 1e-10
```

For CUDA, replace the import above with `from atomiverse.scf import CudaUHF as UHF`.
For closed shells use `CudaRHF` with the molecular charge instead of the two
spin counts. `CudaUHF` requires STO-3G with only s and p shells on every
atom. `CudaRHF` can use shells through f. Both require all-electron bases
without ghost centers. The [NPA roadmap entry](../roadmap/multiscale.md#1-atomic-charges)
lists the basis sets and molecules checked against PySCF.

Population and spin count electrons. Charge uses the Frame charge unit
(elementary charges here). Repeating `npa` replaces these three columns
and preserves the force columns. For a different calculation keep a copy
of the input Frame before calling `npa`, since the general Frame importer
does not accept property columns. With `CudaUHF`, call `calc_energy` again on that
input before a response calculation because NPA releases the UHF reference.

## Further reading

- Jensen, *Introduction to Computational Chemistry* (properties, solvation, relativity).
- Szabo & Ostlund, *Modern Quantum Chemistry*, §§3, 7.
- Excited-state references accompany [Electronic Excitations](electronic-excitations.md).
- Solvent references accompany [Molecules and Environment](molecular-environment.md).
- Scalar-relativistic references accompany [Basis Sets](ch04-basis-sets.md).

How to compare with other programs: [Appendix](appendix-pyscf-oracle.md).

## Questions for reflection

Why can a neutral molecule have an origin-dependent quadrupole? Can two different population schemes both conserve charge while disagreeing on each atom?
