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

For omegaB97M-D3BJ, use the two-body parameters below (ATM is disabled).
The Frame supplies elemental atomic numbers and positions in Å, including
the original elemental Z for atoms treated with an ECP.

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

For an isolated closed-shell H, C or O molecule use a vacuum STO-3G RHF
reference with occupied and virtual orbitals. The reference must outlive
the correction. This example evaluates H₂ at 0.74 Å with radius scale
0.94 and Fermi steepness 20.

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
