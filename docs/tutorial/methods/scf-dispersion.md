# Molecular dispersion corrections (D3 zero, D3BJ, D4, TS)

> The regression runner has been removed. Regression commands below are historical; case sources and oracle records are retained as archived evidence, not current executable checks.

Grimme-type dispersion corrections add a geometry-only London dispersion
energy to a molecular SCF; the correction is independent of the electronic
density and basis. `cpu::scf::D3BJ` is a single-pass Potential with constructor
parameters (PBE defaults). Its `run(const Frame&)` returns an owned energy and
force result in Hartree and Hartree/Bohr without modifying Frame.
`run(Frame&)` overwrites Frame energy in eV; `forces(Frame&)` also overwrites
Frame forces in eV/Å. Mounted beside RKS/UKS, it accumulates one correction
into the parent's energy and requested forces. There is no molecular SCF
`d3bj` flag.

Use `D4.energy(frame)` and `D4.forces(frame)` for a standalone dispersion
correction. Both read the same geometry and leave the Frame unchanged.
When a mean-field calculation already includes D4, adding the standalone
energy again would count the correction twice.

## Evaluating isolated PBE-D3(0) in Python

With HF and Evaluate enabled, use `D3Zero()` to compute the two-body
dispersion correction alone. No basis or SCF calculation is needed.
This example uses a C–O pair with coordinates in Å.

```python
import atomiverse as av
import molpy
from molpy.io import read_xyz

frame = read_xyz(b"2\nC-O pair\nC 0 0 0\nO 3.35 0.1 0.2\n")
molpy.Element.fill_atomic_numbers(frame)
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(100)
driver = av.Evaluate(device="cpu", units="metal").set_evaluator(av.D3Zero())
driver.run(frame)
print(frame.meta["energy"])  # eV
for key in ("fx", "fy", "fz"):
    print(frame["atoms"][key])  # eV/Å
```

Forces are the negative Cartesian energy gradient. Supply elemental
`atomic_number` values from 1 through 103 and use physical run units.
`av.D3Zero` and `atomiverse.scf.D3Zero` name the same evaluator. Its
Python constructor uses fixed PBE parameters with hard cutoffs of 40 Bohr
for coordination and 60 Bohr for dispersion. It ignores periodic images
and excludes three-body ATM terms and stress.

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
evaluation.on(evaluate::Phase::evaluate).add_ref(rks);
evaluation.on(evaluate::Phase::evaluate).add_ref(d3, 1);
evaluation.build();
evaluation.run(frame); // Frame receives combined energy and forces.
```

The default independent CN/pair cutoffs are 40/60 Bohr. See the CPU D3(BJ) qualification record
(`tools/pyscf_oracle/wb97m_d3bj_cpu.md` in the repository) for source provenance, offline dual-oracle pins and scoped validation.

## Archived molecular dispersion cases

All sections run on CPU and evaluate isolated (non-periodic) molecules — the
Frame box is ignored. Besides the D4 section below, the case carries
`d3bj-molecular-pbe` (H₂O D3(BJ) energy with PBE parameters,
historically `cpu::scf::D3BJ{}.energy(frame)`), whose oracle record lives in
the case `REFERENCE.md`. The current standalone equivalent is
`cpu::scf::D3BJ{}.run(static_cast<const cpu::Frame&>(frame)).energy`.
Periodic D3 / D4 live under GPW
([gpw-d3.md](gpw-d3.md), [gpw-d4.md](gpw-d4.md)).

Case: `ctest -R '^scf/dispersion$'` — sources and oracle record in [`regressions/scf/dispersion/`](../../../regressions/scf/dispersion/). One section of the case per `##` heading below: `atv_regressions --case scf/dispersion --section <name>`.

## Common setup and oracle

- System: H₂O, charge 0, O (0, 0, 0.1173); H (0, 0.7572, −0.4692);
  H (0, −0.7572, −0.4692) Å; `Box::cubic(20.0)` on the Frame (ignored). STO-3G with Cartesian shells is recorded
  only for protocol consistency with the molecular KS path.
- Oracle: offline PySCF **2.14.0** + `pyscf-dispersion` (an external-engine
  pin, not a golden of Atomiverse output); never imported by ctest. Protocol:
  `docs/tutorial/appendix-pyscf-oracle.md`.
- Build: `-DATV_BUILD_HF=ON -DATV_BUILD_REGRESSIONS=ON` (CPU build environment
  `buildenv-gcc/2026.03-mpich`, see the repository build notes).
- Roadmap: `docs/roadmap/dft.md` §8 Dispersion corrections.

## dft-d4-h2o-pbe — DFT-D4 dispersion, H₂O / PBE parameters {#dft-d4-h2o-pbe}

### Isolated molecules in Python

D4 uses charge- and coordination-dependent \(C_6\) coefficients and
Becke–Johnson damping. This water example includes the Axilrod–Teller–Muto
(ATM) three-body contribution.

```python
import molpy
import molpy.io
from atomiverse.scf import D4

frame = molpy.io.read_xyz(molpy.io.Text("""3
water
O 0 0 0.1173
H 0 0.7572 -0.4692
H 0 -0.7572 -0.4692
"""))
frame.meta["units_style"] = "electronic"  # coordinates in Å
molpy.Element.fill_atomic_numbers(frame)
d4 = D4(charge=0, s9=1)
print(d4.energy(frame))  # Ha
print(d4.forces(frame))  # Ha/Bohr, one xyz row per atom
```

`atomiverse.D4` is the same class. Its keyword arguments are read-only
after construction. The BJ defaults below use PBE. The charge-scaling
parameters are `ga=3` and `gc=2`, and `wf=6` sets the Gaussian weight
for coordination numbers. Set the net molecular charge for EEQ in units
of the elementary charge (default zero, `charge=1` for ammonium).
The default `s9=0` omits ATM. Setting `s9=1` retains the same pair fit.

For CUDA, use the same water Frame and select the device method explicitly.

```python
from atomiverse.scf import CudaD4

gpu = CudaD4(charge=0, s9=1)
print(gpu.energy(frame))  # Ha
print(gpu.forces(frame))  # Ha/Bohr
```

`atomiverse.CudaD4` names the same class as `atomiverse.scf.CudaD4`.
Both D4 methods take the same keyword-only controls, including the BJ
parameters `s6`, `s8`, `a1` and `a2` (Bohr for `a2`). Reuse the CUDA
instance across geometries to retain its device workspace. Each call
returns a completed result and leaves the input Frame unchanged.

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

const ATV::cpu::scf::D4 d4{};              // PBE-D4 defaults as members
const double e_disp = d4.energy(frame);    // [Hartree]
```

Optional fold-in on a mean-field method (not used by the section):

```cpp
ATV::cpu::scf::RKS rks{ATV::cpu::scf::BasisSet::STO3G, ATV::cpu::scf::XCType::PBE};
rks.d4 = true;
rks.run(frame);
const double ed = rks.energy_disp();       // [Hartree]
```

The section binary takes an optional repeat count (`2000` for the wall twin).

| Path | Role |
| ---- | ---- |
| `dftd4.h` | Public `cpu::scf::D4` |
| `mean_field_method.h` | `d4` flag, `energy_disp()` |

### Historical two-body water measurement (vs PySCF)

Oracle call: `DFTD4Dispersion(mol, xc='pbe', version='d4', atm=True)`
(libdftd4).

| Quantity | Atomiverse / pin | PySCF (offline) | Tol | Notes |
| -------- | ---------------: | --------------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | −0.000195303719 | −0.00019530371933102527 | \(1\times 10^{-6}\) Ha | Two-body ATV vs full D4 (ATM \(\sim 3\times 10^{-11}\) Ha) |

**Tolerance rationale.** Matching geometry, PBE-D4 parameters, EEQ2019
charges, and in-tree polarizability tables track the two-body term of
simple-dftd4 / PySCF well below a micro-Hartree. The gate is
\(1\times 10^{-6}\) Ha on the pure dispersion energy.

### Historical water timing

Both sides loop **2000** evaluations (ATV via argv; PySCF in-process) so
process startup does not dominate the microsecond-scale kernel. Median of 5
repeats.

| Twin | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | ≤10× | Caveat |
| ---- | -------------------------: | -----------------------: | ----: | ---- | ------ |
| D4 energy × 2000 | 0.01143 | 0.02485 | **2.17** | ✓ | Micro-kernel; multi-iter required |

Gate: \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}} \le 10\). Accuracy gate (single
eval): PASS at \(1\times 10^{-6}\) Ha vs the offline pin.

The historical timing covers water energy only. The molecular replay
in `regressions/scf/dispersion/d4-molecular.py` checks energies and every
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
    auto total = ts.run(frame);
    std::cout << total.energy << " " << ts.correction.energy << "\n";
}
```

For the CPU version include `atomiverse/cpu/scf/tkatchenko_scheffler.h`
and replace both `ATV::cuda::scf` qualifiers with `ATV::cpu::scf`.
To isolate the dispersion force by subtraction on CUDA, call
`auto bare = hf.forces(frame);` immediately before `ts.run(frame)`.
For unchanged species and coordinates the correction uses the same
RHF density and bare forces. Changing the geometry triggers a new solve.

The returned total and `correction` use eV and eV/Å. The Frame receives
the total in run units. The relaxed force includes changes in the moving
quadrature, Hirshfeld weights and RHF orbitals. Inspect `atoms` for scaled
atomic parameters and `fixed_forces` for the pair forces at frozen volumes
(Ha/Bohr). The CUDA response requires a stable RHF solution. It stops at a relative residual of 1e-12 and throws if it fails to converge within 400 iterations. The AO integral storage grows as the
fourth power of the AO count. Point charges and periodic boxes are unsupported.
