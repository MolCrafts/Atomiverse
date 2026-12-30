# Molecular dispersion corrections (D3 zero, D3BJ, D4, TS)

Grimme-type dispersion corrections add a geometry-only London dispersion
energy to a molecular SCF; the correction is independent of the electronic
density and basis. `cpu::scf::D3BJ` is a single-pass Potential with constructor
parameters (PBE defaults). Its `calc_energy(const Frame&)` returns an owned energy and
force result in Hartree and Hartree/Bohr without modifying Frame.
`calc_energy(Frame&)` overwrites Frame energy in eV; `calc_forces(Frame&)` also overwrites
Frame forces in eV/Å. Mounted beside RKS/UKS, it accumulates one correction
into the parent's energy and requested forces. There is no molecular SCF
`d3bj` flag.

Use `D4.calc_energy(frame)` and `D4.calc_forces(frame)` for a standalone dispersion
correction. Both read the same geometry and leave the Frame unchanged.
When a mean-field calculation already includes D4, adding the standalone
energy again would count the correction twice.

## Evaluating molecular D3 with three-body dispersion

Use `D3BJ` for Becke–Johnson damping or `D3Zero` for zero damping.
Both default to PBE pair parameters and `s9=0` (two-body dispersion).
Set the dimensionless scale `s9=1` to include the Axilrod–Teller–Muto
(ATM) term once per distinct triple. You can inspect the read-only
`s9` property. Every finite positive value scales both the energy and
forces of the three-body term. Only zero disables it.

This example evaluates an isolated C–N–O triangle. It needs the HF,
Evaluate, potentials and neighbor modules. No basis set or SCF is required.

```python
import atomiverse as atv
import molpy
from molpy.io import read_xyz

frame = read_xyz(b"3\nCNO in angstroms\nC 0 0 0\nN 1.86 0.13 -0.08\nO 0.65 2.67 0.43\n")
molpy.Element.fill_atomic_numbers(frame)
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(100)
for correction in (atv.scf.D3BJ(s9=1), atv.scf.D3Zero(s9=1)):
    driver = atv.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(32.0, 0.3))
    driver.set_evaluator(correction)
    driver.run(frame)
    print(frame.meta["energy"])  # eV
    for key in ("fx", "fy", "fz"):
        print(frame["atoms"][key])  # eV/Å
```

Supply elemental `atomic_number` values from 1 through 103. The constructor
cutoffs `cn_cutoff` (40 Bohr) and `pair_cutoff` (60 Bohr) are independent.
Every ATM edge must be at most 40 Bohr, even if the pair cutoff is shorter.
For any positive `s9`, set the neighbor cutoff to at least the largest of
these three cutoffs in the run's length units. The list excludes its outer
radius, so an equal cutoff requires a positive skin. With zero skin, use
a strictly larger cutoff. Here 32 Å exceeds 60 Bohr.
Only owned atoms contribute, once each, even if the list contains images.
The calculation supplies no stress.

The two damping laws share the same ATM correction at fixed geometry and
coordination cutoff. The correction uses the geometric mean of the three
raw pair radii for damping. Forces include the dependence of the pair
coefficients on coordination. The calculation visits pairs of forward
neighbors of each atom and checks the closing edge. Work scales with the
sum of squared forward neighbor counts, with quadratic storage for pair
coefficients. See [Grimme et al. (2010)](https://doi.org/10.1063/1.3382344).

## Composing molecular D3(BJ)

With HF and Evaluate enabled, mount `atv.scf.D3BJ()` alone for the
isolated two-body correction. To get the corrected total, mount it once
after the electronic method. This example uses the PBE defaults and
prints the energy in eV and forces in eV/Å for each calculation.

```python
import atomiverse as atv
import molpy
import numpy as np
from molpy.io import read_xyz

frame = read_xyz(b"3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n")
molpy.Element.fill_atomic_numbers(frame)
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(100)

correction = atv.Evaluate(device="cpu", units="metal").set_evaluator(atv.scf.D3BJ())
rks = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
rks.set_grid("SG1")
total = atv.Evaluate(device="cpu", units="metal").set_evaluator(rks)
total.set_evaluator(atv.scf.D3BJ())
for driver in (correction, total):
    driver.run(frame)
    print(frame.meta["energy"])
    print(np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]))
```

Each run replaces the previous results on the Frame. Supply elemental
`atomic_number` values from 1 through 103. With `units="electron"`,
use Bohr for positions and read energy in Hartree and forces in Hartree/Bohr.
This example uses the default `s9=0`, so it omits ATM. The molecular model
excludes periodic images and stress.

The PBE defaults are `s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407`.
For ωB97M, use `atv.scf.D3BJ(1.0, 0.3908, 0.5660, 3.1280)`.
The cutoffs `cn_cutoff=40.0` and `pair_cutoff=60.0` independently limit
coordination and dispersion pairs. Both cutoffs and `a2` use Bohr in
every unit style.

All arguments must be finite. The coefficients `s6`, `s8`, `a1`, `a2` and
`s9` must be nonnegative, and at least one of `a1` and `a2` must be
positive. Both cutoffs must be positive.

The same composition in C++ uses the original elemental Z even for
atoms treated with an ECP. Here the Frame positions are in Å.

```cpp
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/cpu/scf/rks.h"

using namespace ATV;
cpu::scf::RKS rks{cpu::scf::BasisSet::Def2TZVPPD, cpu::xc::XCType::WB97M};
cpu::scf::D3BJ d3{1.0, 0.3908, 0.5660, 3.1280};
cpu::Evaluate evaluation;
evaluation.set_serial_on_replica();
evaluation.set_units("metal");
evaluation.on(evaluate::Phase::evaluate).add_ref(rks);
evaluation.on(evaluate::Phase::evaluate).add_ref(d3, 1);
evaluation.build();
evaluation.run(frame); // Frame receives combined energy and forces.
```

The default independent CN/pair cutoffs are 40/60 Bohr. The [comparison record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/pyscf_oracle/wb97m_d3bj_cpu.md) lists the sources and reference values.

## Molecular and periodic corrections

These evaluators treat isolated (non-periodic) molecules; the
Frame box is ignored. Periodic D3 / D4 live under GPW
([gpw-d3.md](gpw-d3.md), [gpw-d4.md](gpw-d4.md)).

Record of the comparison with the reference program: [`regressions/scf/dispersion/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion).

## Common setup and oracle

- System: H₂O, charge 0, O (0, 0, 0.1173); H (0, 0.7572, −0.4692);
  H (0, −0.7572, −0.4692) Å; `Box::cubic(20.0)` on the Frame (ignored). STO-3G with Cartesian shells is recorded
  only for protocol consistency with the molecular KS path.
- Oracle: PySCF **2.14.0** + `pyscf-dispersion`; see
  [External References](../appendix-pyscf-oracle.md).
- Build: a CPU build with `-DATV_BUILD_HF=ON`.
- Backends: [DFT roadmap](../../roadmap/dft.md).

## dft-d4-h2o-pbe — DFT-D4 dispersion, H₂O / PBE parameters {#dft-d4-h2o-pbe}

### Isolated molecules in Python

D4 uses charge- and coordination-dependent \(C_6\) coefficients and
Becke–Johnson damping. This water example includes the Axilrod–Teller–Muto
(ATM) three-body contribution.

```python
import molpy
import molpy.io
from atomiverse.scf import D4

frame = molpy.io.read_xyz(
    molpy.io.Text("""3
water
O 0 0 0.1173
H 0 0.7572 -0.4692
H 0 -0.7572 -0.4692
""")
)
frame.meta["units_style"] = "electronic"  # coordinates in Å
molpy.Element.fill_atomic_numbers(frame)
d4 = D4()
d4.set_three_body(1)
print(d4.calc_energy(frame))  # Ha
print(d4.calc_forces(frame))  # Ha/Bohr, one xyz row per atom
```

The BJ defaults below use PBE, and
`set_damping(s6, s8, a1, a2)` takes those of another functional.
`set_reference_weighting(ga, gc, wf)` changes the charge scaling (`ga=3`,
`gc=2`) and the Gaussian weight for coordination numbers (`wf=6`). Set the
net molecular charge for EEQ in units of the elementary charge with
`set_charge` (default zero, 1 for ammonium). The default omits ATM.
`set_three_body(1)` adds it and retains the same pair fit.

Supply a nonempty Frame with declared units, distinct atomic positions and unsigned
`atomic_number` values with D4 reference states (Z = 1–94). The box is
ignored. Forces are analytic negative energy gradients, returned as an
independent float64 array of shape `(N, 3)`. This isolated calculation
does not compute cell stress.

### Adding D4 to molecular PBE

Attach the correction once. The charge used for electronegativity
equalization (EEQ) must equal the molecular charge, including for ions.
This example compares neutral water with its doublet cation.

```python
import atomiverse as atv
import molpy
import molpy.io

frame = molpy.io.read_xyz(
    molpy.io.Text("""3
water
O 0 0 0.1173
H 0 0.7572 -0.4692
H 0 -0.7572 -0.4692
""")
)
frame.meta["units_style"] = "electronic"
molpy.Element.fill_atomic_numbers(frame)
frame.box = molpy.Box.cube(20.0)

neutral = atv.scf.RKS("STO-3G", "PBE")
cation = atv.scf.UKS("STO-3G", 5, 4, "PBE", charge=1)
for method in (neutral, cation):
    method.set_grid("Fine")
    d4 = atv.scf.D4()
    d4.set_charge(method.charge)
    d4.set_three_body(1)
    method.set_dispersion(d4)
    forces = method.calc_forces(frame)  # eV/Å
    print(method.energy(), method.energy_disp())  # total and D4 in Ha
    method.set_dispersion(None)
    print(method.calc_energy(frame).energy_ha)  # bare PBE in Ha
```

D4 depends on geometry and charge, so it leaves the self-consistent
orbitals unchanged. The total already includes D4. Adding the standalone
result again would double count it. With electronic units the Frame holds
the total in both `energy` and `energy_electronic` in eV. A force call
overwrites `fx`, `fy`, and `fz` in eV/Å. An energy call preserves those
columns.

The method copies the parameters. To change them, edit the snapshot from
`method.dispersion` and pass it back to `set_dispersion`. D4 cannot be
combined with VV10.

Attaching, replacing or clearing D4 preserves the last run's `energy()`
and `energy_disp()`. After clearing D4, `energy_disp()` returns zero on
the next run. After any successful `set_dispersion` call, run the method
to convergence again before reading grid or spin diagnostics such as
`RKS.grid_electrons()` or `UKS.spin_square()`. A charge mismatch raises
`ValueError` and leaves the previous correction and diagnostics intact.

### Method

**Two-body DFT-D4 with BJ damping** (Caldeweyher et al., *J. Chem. Phys.*
**150**, 154122 (2019)):

\[
E_{\mathrm{disp}}^{(2)} = -\sum_{A<B}\left[
  \frac{s_6\,C_6^{AB}}{R_{AB}^6 + f(R_0^{AB})^6}
  + \frac{s_8\,C_8^{AB}}{R_{AB}^8 + f(R_0^{AB})^8}
\right],
\quad
f(R_0) = a_1 R_0 + a_2,
\]

\[
R_0^{AB}=\sqrt{3\,r_4^{A} r_4^{B}},\qquad
C_8^{AB}=3\,C_6^{AB}\,r_4^{A} r_4^{B}.
\]

**Charge / CN model.** Partial charges from EEQ2019; coordination numbers are
EN-weighted erf CNs; \(C_6\) from reference polarizability interpolation
(in-tree tables, \(Z\le 94\)). Defaults: \(g_a=3\), \(g_c=2\), \(w_f=6\).

**PBE-D4 BJ parameters** (SAW190103, BJ+ATM fit set; two-body scales used
here):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(s_6\) | 1 | dimensionless |
| \(s_8\) | 0.95948085 | dimensionless |
| \(a_1\) | 0.38574991 | dimensionless |
| \(a_2\) | 4.80688534 | Bohr |

### Implementation

```cpp
#include "atomiverse/cpu/scf/dftd4.h"

const ATV::cpu::scf::D4 d4{};              // PBE-D4 defaults
const double e_disp = d4.calc_energy(frame);    // [Hartree]
```

To add the correction to a mean-field energy:

```cpp
ATV::cpu::scf::RKS rks{ATV::cpu::scf::BasisSet::STO3G, ATV::cpu::xc::XCType::PBE};
rks.set_dispersion(ATV::cpu::scf::D4{});
rks.calc_energy(frame);
const double ed = rks.energy_disp();       // [Hartree]
```

| Path | Role |
| ---- | ---- |
| `dftd4.h` | Public `cpu::scf::D4` |
| `mean_field_method.h` | `set_dispersion()`, `energy_disp()` |

### Two-body water energy (vs PySCF)

Oracle call: `DFTD4Dispersion(mol, xc='pbe', version='d4', atm=True)`
(libdftd4).

| Quantity | Atomiverse / pin | PySCF | Tol | Notes |
| -------- | ---------------: | --------------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | −0.000195303719 | −0.00019530371933102527 | \(1\times 10^{-6}\) Ha | Two-body ATV vs full D4 (ATM \(\sim 3\times 10^{-11}\) Ha) |

**Tolerance rationale.** Matching geometry, PBE-D4 parameters, EEQ2019
charges, and in-tree polarizability tables track the two-body term of
simple-dftd4 / PySCF well below a micro-Hartree. The tolerance is
\(1\times 10^{-6}\) Ha on the pure dispersion energy.

### Water timing

Both sides loop **2000** evaluations so
process startup does not dominate the microsecond-scale kernel. Median of 5
repeats.

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) |
| ---- | -------------------------: | -----------------------: | ----: |
| D4 energy × 2000 | 0.01143 | 0.02485 | **2.17** |

The script [`scf/dispersion/d4-molecular.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/dispersion/d4-molecular.py) checks energies and every
force component against dftd4 4.3.1 for water, a mixed-halogen cluster
and ammonium, including the change when ATM is switched on.

### References

- E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher,
  C. Bannwarth, S. Grimme, *J. Chem. Phys.* **150**, 154122 (2019)

## Molecular Tkatchenko–Scheffler dispersion

### PBE energy and relaxed forces in Python

For a neutral closed-shell molecule containing only H, C and O, supply a
Frame without a box. The following calculation uses conventional Coulomb
integrals and the Fine grid. The reference must have no ghost centres,
effective core potentials, external fields, embedding or other dispersion.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=150)
ks.set_convergence(1e-11, residual=1e-10)
ks.set_grid("Fine")
ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
print(ts.sr, ts.damping)
result = ts.calc_energy(frame)
print(ks.energy(), ts.correction_ha, result.energy_ha)
print(ts.volume_ratios, ts.c6, ts.volume_derivatives_ha)
forces = ts.calc_forces(frame)
print(forces, ts.correction.forces, ts.correction.fixed_forces)
```

The three energies are the bare PBE energy including nuclear repulsion,
the TS correction and their sum, all in Hartree. Both `energy` and
`energy_electronic` on the Frame receive the sum in Frame units (here eV).
A failed PBE or TS response solve leaves the Frame energy and forces unchanged.
Even a Frame conversion error invalidates
the results on that TS object until its next successful call. Other TS objects
that share the reference keep their own results.
The energy call leaves Frame forces untouched. The force call solves PBE
once and writes the corrected forces in Frame units. It returns an
$(N,3)$ array in eV/Å. The snapshot `ts.correction.forces` gives the TS
contribution alone in eV/Å. `ts.correction.fixed_forces`
gives the pair forces in Ha/Bohr with volume ratios held constant.
A subsequent energy call returns both force arrays to empty.

TS samples the final density on the signed Fine grid. Each dimensionless
volume ratio is the third radial moment of the Hirshfeld density divided by
that of the neutral free atom. The atomic C6 coefficients (Ha Bohr⁶) scale
with the square of that ratio. `volume_derivatives_ha` gives the partial
derivative of the TS energy in Hartree with respect to each ratio at fixed
geometry and fixed other ratios. All three arrays follow Frame order.
The read-only Fermi radius scale `sr` and steepness `damping` are available
before the solve. Both are dimensionless, here 0.94 and 20 respectively.
Every distinct pair contributes once, including pairs within a molecule.
The correction never enters the Kohn–Sham potential.

For a nuclear coordinate $x$, the relaxed correction is

$$
F_x^{\rm TS}=-\left.\partial_x E_{\rm TS}\right|_P
              - V:\partial_x P,\qquad V=\partial E_{\rm TS}/\partial P .
$$

The first term includes motion of the grid, basis and Hirshfeld weights
at fixed AO density matrix $P$. The second uses one singlet response solve
for all coordinates. With $V$ held fixed in the moving AO basis, the
derivative of the stationary nuclear gradient of
$E_{\rm PBE}+t\,\mathrm{Tr}(VP)$ with respect to $t$ gives $V:\partial_x P$.
Two gradient evaluations at opposite perturbations approximate this mixed
derivative. The occupied orbitals are reorthonormalized and the overlap
derivative includes the perturbed Fock matrix. This requires a gapped
closed shell with integer occupations and unmodified PBE exchange.

### Relaxed RHF forces

Use a closed-shell molecule containing only H, C and O. The reference
must be vacuum RHF with STO-3G, occupied and virtual orbitals, and no
density fitting, X2C, other dispersion, ghosts, point charges or external
field. Leave the Frame unboxed, even for a molecule in a large cell.

The Python object keeps the RHF reference alive. One call solves RHF and
adds the TS correction. For H₂ at 0.74 Å, use a dimensionless radius scale
of 0.94 and Fermi steepness of 20. The read-only properties `ts.sr` and
`ts.damping` report these two settings.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = None
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", charge=0, max_iter=200)
rhf.set_convergence(1e-13, residual=1e-12)
ts = atv.scf.TkatchenkoScheffler(rhf, sr=0.94, damping=20)
forces = ts.calc_forces(frame)
correction = ts.correction
print(frame.meta["energy"], forces)  # RHF + TS, eV and eV/Å
print(correction.energy, correction.forces)  # TS alone, eV and eV/Å
print([atom.volume for atom in correction.atoms])
```

`calc_forces` returns an independent (N, 3) array in eV/Å. It writes the
totals to `energy`, `energy_electronic` and the `fx`, `fy`, `fz` columns in
Frame units. `rhf.energy()` remains the bare RHF energy in Hartree.

`ts.correction` returns a snapshot of the last successful `calc_forces` call and
raises `RuntimeError` before the first success. Its `grid_points` counts
quadrature points before screening. Each entry of `atoms` gives the
dimensionless Hirshfeld volume ratio, scaled `alpha` (Bohr³), `c6`
(Ha Bohr⁶), `radius` (Bohr) and `adjoint`, the energy derivative with
respect to that ratio (Ha), in Frame order. Compare `forces` with
`fixed_forces` (Ha/Bohr) after converting units to see the effect of
volume relaxation.

In C++, keep the reference alive for the lifetime of the correction.

```cpp
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
#include <iostream>

int main() {
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_mass)[i] = 1.008;
        frame.span(ATV::kAtom_x)[i] = 0.;
        frame.span(ATV::kAtom_y)[i] = 0.;
        frame.span(ATV::kAtom_z)[i] = i * .74;
    }
    ATV::cuda::scf::RHF hf(ATV::cpu::scf::BasisSet::STO3G, 0, 1e-13, 200);
    ATV::cuda::scf::TkatchenkoScheffler ts(hf, .94, 20.);
    auto total = ts.calc_forces(frame);
    std::cout << total.energy << " " << ts.correction().total.energy << "\n";
}
```

For the CPU version include `atomiverse/cpu/scf/tkatchenko_scheffler.h`
and replace both `ATV::cuda::scf` qualifiers with `ATV::cpu::scf`.
To isolate the dispersion force by subtraction on CUDA, call
`auto bare = hf.calc_forces(frame);` immediately before `ts.calc_forces(frame)`.
For unchanged species and coordinates the correction uses the same
RHF density and bare forces. Changing the geometry triggers a new solve.

The returned total and `correction().total` use eV and eV/Å. The Frame receives
the total in run units. The relaxed force includes changes in the moving
quadrature, Hirshfeld weights and RHF orbitals. Inspect `correction().atoms`
for scaled atomic parameters and `correction().fixed_forces` for the pair forces at frozen volumes
(Ha/Bohr). The CUDA response requires a stable RHF solution. It stops at a relative residual of 1e-12 and throws if it fails to converge within 400 iterations. The AO integral storage grows as the
fourth power of the AO count. Point charges and periodic boxes are unsupported.

## Molecular MBD@rsSCS

Use `atv.scf.MBD` for an isolated molecule or cluster with distinct
positions and no box. `calc_energy(frame)` returns the dispersion
correction in Hartree and leaves the Frame unchanged. For a **neutral
closed shell** with an RHF reference, `calc_forces(frame)` returns
the **total RHF + MBD forces** in eV/Å and writes total energy and
forces to the Frame in its own units. The reference retains its bare
RHF result. Stress is unavailable.

For H, C and O, `MBD(rhf, beta)` retains a vacuum RHF/STO-3G reference.
Each call solves RHF on the supplied geometry and integrates the converged
density on the same signed grid as `TkatchenkoScheffler.calc_volumes`.
It ignores any volume column. Add the correction to the bare RHF energy
as in this H₂ example.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = None
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))  # Å
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", charge=0, max_iter=150)
rhf.set_convergence(1e-11, residual=1e-12)
mbd = atv.scf.MBD(rhf, 0.83)
dispersion = mbd.calc_energy(frame)
assert rhf.converged()
print(dispersion, rhf.energy() + dispersion)  # Ha
print(mbd.screened_alpha)  # Bohr³ in Frame order

forces = mbd.calc_forces(frame)
print(frame.meta["energy"], forces)  # total eV, eV/Å
print(mbd.correction_energy, mbd.correction_forces)  # dispersion alone, eV and eV/Å
print(mbd.fixed_forces, mbd.adjoint)  # Ha/Bohr and Ha
```

The force call solves RHF once. It differentiates screening at fixed
ratios (`fixed_forces`) and adds the response of the Hirshfeld ratios,
including motion of the grid, its weights and the atomic orbitals.
`adjoint` holds one energy derivative per dimensionless ratio. The
read-only force diagnostics return independent copies and require
a fresh `calc_forces` after an energy-only call.

For fixed volumes, use `atv.scf.MBD(beta=0.83, damping=6.0)` with atomic
numbers 1 through 102. Supply one positive finite dimensionless ratio
$V_i/V_i^{\rm free}$ per atom in the float64 column `atoms.hirshfeld_ratio`.
For example, to freeze the H₂ volumes from the preceding calculation,

```python
ts = atv.scf.TkatchenkoScheffler(rhf, sr=0.94, damping=20)
ratios = ts.calc_volumes(frame)
frame["atoms"].insert("hirshfeld_ratio", ratios)
print(atv.scf.MBD().calc_energy(frame))  # Ha
```

The separate `ts.calc_volumes(frame)` call writes the bare RHF energy
in Frame units and leaves `ts.correction` unchanged. TS damping parameters
do not enter the integral. A model constructed without RHF accepts only
energy calls. A frozen volume column cannot supply the density response.

The default damping follows the PBE convention even for ratios obtained
from RHF. The read-only `screened_alpha` property returns a copy from the
last successful call and is empty before the first one. Concurrent Python
calls on one model publish complete snapshots in completion order. For an interaction
energy subtract the energies of the individual fragments at their frozen
ratios. At large separation the interaction vanishes while each polyatomic
fragment retains its internal dispersion.

Following [Ambrosetti et al. (2014)](https://doi.org/10.1063/1.4865104),
scale the free-atom polarizability, dispersion coefficient and radius by
$v$, $v^2$ and $v^{1/3}$ respectively. In atomic units,
$\omega_i=4C_{6i}/(3\alpha_i^2)$ and
$\alpha_i(iu)=\alpha_i/[1+(u/\omega_i)^2]$.
At each frequency the inverse response has diagonal blocks
$I/\alpha_i(iu)$ and off-diagonal Gaussian dipole tensors weighted by
$1-f$, where $f=[1+\exp(-a(r/[\beta(R_i+R_j)]-1))]^{-1}$.

Solving $AX=\mathbf{1}_N\otimes I_3$ sums the blocks of $A^{-1}$ along
each atom row. Thus $s_i(u)=\mathrm{Tr}(X_i)/3$ includes the response
of all other atoms. The three right-hand sides avoid a full inverse
while retaining cubic time and quadratic storage. Use $\bar\alpha_i=s_i(0)$
and integrate $\bar C_{6i}=(3/\pi)\int_0^\infty s_i(u)^2\,du$ with
15 Gauss–Legendre points mapped by $u=0.6(1+x)/(1-x)$.
Recompute the frequencies and use screened radii
$\bar R_i=R_i(\bar\alpha_i/\alpha_i)^{1/3}$ for the long-range damping.

The coupled matrix has diagonal blocks $\bar\omega_i^2 I$ and
off-diagonal blocks $\bar\omega_i\bar\omega_j\sqrt{\bar\alpha_i\bar\alpha_j}
f(I-3\hat r\hat r^T)/r^3$. Its eigenvalues give
$E_{\rm disp}=\frac12\sum_p\sqrt{\lambda_p}-\frac32\sum_i\bar\omega_i$.
A failed solve, nonpositive or nonfinite screened polarizability, or unstable
mode raises an error.

For the [analytic derivative](https://doi.org/10.1039/C5SC03234B),
diagonalize the coupled matrix as $U\Lambda U^T$. Its energy derivative
is $U\Lambda^{-1/2}U^T/4$. Include the derivative of the uncoupled
frequencies as well. For each frequency the three columns of $Y$ solve
$A^T Y=\partial E_{\rm disp}/\partial X$ using the factors from screening.
The contraction $-\mathrm{Tr}(Y^T dA\,X)$ gives the screening contribution
for every displacement and volume change. With $L_i=\partial E_{\rm disp}/\partial v_i$,
the relaxed correction is $F_{\rm fixed}-(dv/dR)^T L$. A coupled
RHF solve includes orbital relaxation and overlap derivatives.
