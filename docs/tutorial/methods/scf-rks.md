# Restricted Kohn–Sham DFT (RKS)

Restricted Kohn–Sham DFT describes a closed-shell system (\(n_\alpha =
n_\beta\), one set of spatial MOs) with an exchange–correlation functional
integrated on a molecular quadrature grid; hybrids add a fraction of exact
exchange in the Fock build and double hybrids add scaled MP2 on the KS
orbitals. The public method is `cpu::scf::RKS{basis, xc}` (`set_convergence`,
`set_max_iter`, `set_grid`, …) with `calc_energy(frame)` and analytic `calc_forces(frame)`.
Companion types bind it for the rest: `cpu::scf::MP2<cpu::scf::RKS>{rks}`
(`set_spin_scaling`, `calc_energy(frame)`) completes a double hybrid,
and `cpu::scf::Hessian<cpu::scf::RKS>{rks}.run(frame)` gives the nuclear
Hessian (`cpu/scf/post_hf.h`, `cpu/scf/response.h`). Functional metadata are
free lookups: `hybrid_exchange_fraction`, `hybrid_pt2_fraction`, `is_gga`,
`rsh_exchange_params`.

In each molecular RKS or UKS iteration, the energy change used for convergence
compares two complete energy evaluations. Each uses the same density for the
core Hamiltonian trace, Coulomb energy, exchange and correlation. The density
from diagonalization enters the next iteration.

Background:
[Ch. 5](../ch05-kohn-sham-dft.md), [Ch. 6](../ch06-hybrid-dft.md).

Record of the comparison with the reference program: [`regressions/scf/rks/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rks).

## M06-2X for water

The [M06-2X hybrid](https://doi.org/10.1007/s00214-007-0310-x)
combines 54% exact exchange with a semilocal functional of the density,
its gradient and the orbital kinetic energy density. Use `xc="M06-2X"`
(`XCType::M062X` in C++) for a closed shell. The analytic forces
include the motion and reweighting of the atom-centred grid.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
bohr = np.array([[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]])
for axis, column in zip("xyz", bohr.T, strict=True):
    atoms.insert(axis, column / 1.8897261245650618)
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms

method = atv.scf.RKS("def2-SVP", xc="M06-2X", tol=1e-11, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8)
method.set_convergence(1e-11, residual=1e-8)
forces = method.calc_forces(frame)
print(method.energy(), forces)  # Ha and eV/Å
```

For energy alone, read `method.calc_energy(frame).energy_ha`. To check
angular convergence, use `method.set_grid(100, 770)` before the solve
for an unpruned grid of 100 radial shells and 770 Lebedev points per
shell on every atom. M06-2X requires molecular RKS or UKS. ROKS and
periodic grids lack the required kinetic density path.
See the [DFT roadmap](../../roadmap/dft.md) for backend coverage.

## Semilocal optB88 for asymmetric water

`OptB88VdW` selects optB88 exchange and original PW92 local correlation
(LibXC 139 and 12). The molecular energy excludes nonlocal vdW-DF
correlation, dispersion corrections and exact exchange. `Fine`, the
default, is the level-3 grid.

Both the energy and orbital-gradient criteria must pass for convergence.

```python
import molpy
import numpy as np
from atomiverse.scf import RKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
xyz = np.array([[0.2, -0.1, 0.3], [0.97, 0.36, -0.14], [-0.31, 0.64, -0.37]])  # Å
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
method = RKS(basis="STO-3G", xc="OptB88VdW", tol=1e-12, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8, start=1)
method.set_convergence(method.tol, residual=1e-8)
forces = method.calc_forces(frame)
print(method.energy(), forces)  # Hartree and eV/Å
```

For energy alone, call `method.calc_energy(frame)` and read `method.energy()`.

## Common setup and oracle

- System: gas-phase H₂O, charge 0, closed shell; O (0, 0, 0.1173),
  H (0, 0.7572, −0.4692), H (0, −0.7572, −0.4692) Å;
  20 Å cubic box (does not enter the molecular SCF). Basis STO-3G, Cartesian
  in the pins (`cart=True`; s/p only, cart ≡ spherical for this basis).
- Oracle: PySCF **2.14.0**; see [External References](../appendix-pyscf-oracle.md).
- Build: a CPU build with `-DATV_BUILD_HF=ON`.
- Backends: [DFT roadmap](../../roadmap/dft.md).

## blyp-water-sto3g — BLYP GGA, H₂O / STO-3G {#blyp-water-sto3g}

Pure semi-local GGA: B88 exchange + LYP correlation, **no** HF exchange
(\(\alpha_{\mathrm{hf}}=0\)), exposed as `XCType::BLYP`.

### Theory

BLYP is the pure-GGA counterpart of B3LYP: the same semi-local pieces, no
hybrid mixing. It compares hybrid vs pure GGA without changing the
correlation form.

### Practice

```cpp
cpu::scf::RKS rks{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::BLYP};
rks.set_convergence(1e-10);
rks.set_max_iter(100);
rks.calc_energy(frame);   // rks.energy() [Ha]; kEnergy [eV] on the Frame
```

### Results

#### Accuracy vs PySCF 2.14.0 (`xc='blyp'`)

| Quantity | Pin (Ha) | Tol |
| -------- | -------: | --- |
| \(E_{\mathrm{BLYP}}\) | **−75.277447482665** | **1e-6** |

#### Speed

| Calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r=T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) |
| ---- | ---------------------: | -------------------: | ----: |
| `rks` BLYP | 6.57 s | 14.87 s | **2.26** |

## b2plyp-h2o — B2PLYP double hybrid, H₂O / STO-3G {#b2plyp-h2o}

### Summary

Restricted B2PLYP (Grimme 2006) total energy on water / STO-3G: hybrid KS
(\(a_x=0.53\) HF + semi-local B88/LYP) plus scaled canonical RMP2 on the KS
orbitals (\(a_c=0.27\)). The path is `RKS{basis, XCType::B2PLYP}` bound by
`MP2<RKS>` with both spin scales equal to `hybrid_pt2_fraction(B2PLYP)`; KS SCF
alone is not the double-hybrid total. The PySCF pin is composed as
`0.53*HF + 0.47*B88 + 0.73*LYP` + \(a_c\cdot E_{\mathrm{MP2}}\) (libxc
often lacks a named B2PLYP composite).

### Method

**Double-hybrid XC (Grimme B2PLYP).**

\[
E_{\mathrm{xc}}
  = (1-a_x)\,E_x^{\mathrm{B88}}
  + a_x\,E_x^{\mathrm{HF}}
  + (1-a_c)\,E_c^{\mathrm{LYP}}
  + a_c\,E_c^{\mathrm{MP2}},
\qquad a_x = 0.53,\quad a_c = 0.27.
\]

Semi-local absolute scales in the grid evaluator: \(0.47\) B88 + \(0.73\)
LYP. Exact exchange \(a_x\) is injected by the Fock builder
(`hybrid_exchange_fraction`); PT2 is **not** inside `evaluate_xc`.

**Spin / reference.** Correlation is closed-shell canonical RMP2 on the
converged KS orbitals and orbital energies (the composition class of PySCF
`mp.MP2(mf)`). Spin-component scales are set equal,
\(c_{\mathrm{OS}}=c_{\mathrm{SS}}=a_c\), so

\[
E_{\mathrm{corr}} = a_c\,(E_{\mathrm{OS}}+E_{\mathrm{SS}}),\qquad
E_{\mathrm{tot}} = E_{\mathrm{KS}} + E_{\mathrm{corr}}.
\]

**Key approximations / exclusions.**

- Canonical \(O(N^5)\) RMP2 in the reference values: no RI, all electrons correlated.
- Fine quadrature for the hybrid-KS semi-local part.
- No B2PLYP analytic forces, Hessian, TDDFT, or open-shell (UKS/ROKS) double
  hybrid.
- No other double hybrids (B2GP-PLYP, DSD-*, PBE0-DH, ωB97X-2, SCS-DH).

### Implementation

```cpp
using ATV::cpu::xc::XCType;
ATV::cpu::scf::RKS rks{ATV::cpu::scf::BasisSet::STO3G, XCType::B2PLYP};
rks.set_convergence(1e-10);
rks.set_max_iter(100);

const double a_c = ATV::cpu::xc::hybrid_pt2_fraction(XCType::B2PLYP); // 0.27
ATV::cpu::scf::MP2<ATV::cpu::scf::RKS> mp_corr{rks};
mp_corr.set_spin_scaling(a_c, a_c);

const ATV::cpu::scf::MP2Result dh = mp_corr.calc_energy(frame);
// rks.energy()      [Ha] hybrid KS only
// dh.e_corr_os/ss   [Ha] unscaled channels
// dh.e_corr         [Ha] a_c * (OS+SS)
// dh.e_tot          [Ha] E_KS + a_c * E_MP2
```

Functional metadata (no bag type):

| Helper | B2PLYP value |
| ------ | -----------: |
| `hybrid_exchange_fraction` | 0.53 |
| `hybrid_pt2_fraction` | 0.27 |
| `is_gga` | `true` |

| Path | Role |
| ---- | ---- |
| `rks.h` | `RKS` ctor / `XCType` latch |
| `xc_functional.h` | `XCType::B2PLYP`, hybrid/PT2 fractions, `evaluate_xc` |
| `post_hf.h` | `MP2<Method>`, `set_spin_scaling` |
| `src/cpu/xc/xc_functional.cpp` | B2PLYP semi-local grid + fraction tables |

### Validation (vs PySCF)

| Item | Value |
| ---- | ----- |
| Oracle SCF | `conv_tol = 1e-12` |
| Atomiverse SCF | `tol = 1e-10`, Fine grid |
| PySCF XC string | `0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP` |
| Tol | **1×10⁻⁶ Ha** on e_ks, unscaled MP2, PT2, e_tot |

**Pinned energies [Hartree]:**

| Quantity | Pin (PySCF 2.14.0) | Tol | Notes |
| -------- | -----------------: | --- | ----- |
| \(E_{\mathrm{KS}}\) (hybrid only) | −75.198832360592 | 1e-6 Ha | `rks.energy()` after the MP2 run |
| \(E_{\mathrm{MP2}}\) (unscaled) | −0.044726379786 | 1e-6 Ha | `e_corr_os + e_corr_ss` |
| \(a_c\cdot E_{\mathrm{MP2}}\) | −0.012076122542 | 1e-6 Ha | `dh.e_corr` |
| **\(E_{\mathrm{B2PLYP}}\) total** | **−75.210908483134** | **1e-6 Ha** | `dh.e_tot` |

### Performance

Median of three or more runs on one thread.

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r=T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) | Caveat |
| ---- | -------------------------: | -----------------------: | --------------------------------------: | ------ |
| `b2plyp` H₂O/STO-3G | 0.291 | 0.509 | **1.75** | composed hybrid KS + scaled MP2 both sides |

On this tiny STO-3G system the wall ratio does not forecast large-basis
\(O(N^5)\) MP2 scaling.

### Limitations

- Energy only: no B2PLYP nuclear forces, Hessian, or response (TDA/TDDFT).
- Restricted closed-shell only; no open-shell double hybrids.

### References

- Grimme, S. *J. Chem. Phys.* **124**, 034108 (2006), doi:10.1063/1.2148954 (B2PLYP parameters \(a_x=0.53\), \(a_c=0.27\)).
- Becke, A. D. *Phys. Rev. A* **38**, 3098 (1988) (B88); Lee–Yang–Parr *Phys. Rev. B* **37**, 785 (1988) (LYP).

## rks-hessian-h2o-sto3g — RKS nuclear Hessian, H₂O / LSDA / STO-3G {#rks-hessian-h2o-sto3g}

### Cartesian Hessian in Python

Use a tight SCF tolerance because the gradient difference is divided by
twice the displacement (0.0001 Bohr). This example computes the full
9 × 9 energy Hessian in eV/Å².

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms

ks = scf.RKS("STO-3G", "LSDA", tol=1e-12, max_iter=200)
ks.set_grid("Fine")
ks.set_init_guess("minao")
ks.set_convergence(ks.tol, residual=1e-8)
ks.set_level_shift(0.2)  # Hartree
h = scf.Hessian(ks).run(frame)
print(ks.energy(), h.shape, h[2, 5])
```

The reference and both signs of every displacement use the same virtual
orbital shift during SCF. Omit `ks.set_level_shift` to use the default of zero.
If you select an effective core potential with `ks.set_ecp`, every displaced
solve uses that potential and the same valence electron count.

Here `h[2, 5]` couples the first two atoms along z. The array owns its
data. The call updates the reference energy and leaves all coordinates
and force columns unchanged. A failed SCF raises `RuntimeError`.

### Summary

Computes the Cartesian nuclear Hessian
\(\partial^2 E_{\mathrm{RKS}}/\partial R_i\partial R_j\) by central finite
difference of **analytic** RKS nuclear forces (KS gradient with grid-response
XC), not a full CPKS closed form, for water with LSDA (Slater–VWN5) / STO-3G.
`Hessian<RKS>::run` returns a dense \(3N\times 3N\) matrix in eV/Å²
(`cpu::vib::HessianResult`). The pin is a PySCF 2.14.0 FD of analytic RKS
gradients (same algorithm class).

### Method

**Energy.** LSDA = Slater exchange + VWN5 correlation, integrated on a
molecular grid (`GridLevel::Fine` for the comparison with PySCF).

**Forces.** Analytic nuclear gradient from the KS Lagrangian /
energy-weighted density path, including semi-local XC and Becke grid-response
terms (`RKS::calc_forces`). Public units: eV/Å.

**Hessian.** Central FD of analytic forces, step \(h = 10^{-4}\) Bohr
(displaced in Å via CODATA conversion), then symmetrized:
\[
g = -F,\qquad
H_{ij} \approx \frac{g_i(+h\,e_j) - g_i(-h\,e_j)}{2h},
\]
with \(H\) reported in eV/Å². A fresh RKS SCF runs per displacement (no
DIIS/MO state bleed). For \(N=3\) atoms this is \(2\times 3N = 18\) force
evaluations (plus the reference SCF restore) — the same algorithm class as the
reference and as `Hessian<ROHF>`.

**Not included.**

- Analytic CPKS / PySCF `hessian.RKS` closed form with nuclear XC second
  derivatives (ALDA/response pieces are exercised by TDDFT).
- Mass-weighting, frequencies, IR intensities (those live on `vib::Hessian*` /
  RHF analytic Hessian paths).
- Density-fitting RI Hessian (throws; no silent fallback).
- Hybrid functionals in the reference values (LSDA only). The UKS Hessian is
  [`uks-hessian-o2-sto3g`](scf-uks.md#uks-hessian-o2-sto3g).

### Implementation

```cpp
// H₂O: Z = 8,1,1; 20 Å cubic box (gas phase)
ATV::cpu::scf::RKS rks{ATV::cpu::scf::BasisSet::STO3G, ATV::cpu::xc::XCType::LSDA};
rks.set_convergence(1e-12);
rks.set_max_iter(200);
rks.set_grid(ATV::cpu::scf::GridLevel::Fine);

const ATV::cpu::vib::HessianResult res =
    ATV::cpu::scf::Hessian<ATV::cpu::scf::RKS>{rks}.run(frame);
// res.hessian: [9,9] dense, eV/Å²; res.n_atoms == 3
// rks.energy() [Ha] at the restored reference geometry
```

| Path | Role |
| ---- | ---- |
| `rks.h`, `response.h` | Public `RKS`, `Hessian<Method>` |
| `src/cpu/scf/response.cpp`, `src/cpu/scf/nuclear_hessian.cpp` | FD-of-forces implementation |
| `hessian_result.h` | `HessianResult` contract |

### Validation (vs PySCF)

Oracle class: central FD of the PySCF **2.14.0** analytic RKS nuclear
gradient (`mf.nuc_grad_method().kernel()`), \(h=10^{-4}\) Bohr, symmetrized;
units via Atomiverse CODATA factors (`kHartreeInEv = 27.211386245988`,
`kBohrInAngstrom = 0.529177210903`). PySCF analytic `mf.Hessian().kernel()`
is a **different** algorithm (closed form) and is recorded only as a
cross-check (max element abs vs the FD Hessian \(\lesssim 4.34\cdot 10^{-2}\)
eV/Å²).

| Item | Value |
| ---- | ----- |
| SCF | RKS, `xc = "LDA,VWN"`, `conv_tol = 1e-12` |
| Grid | ATV `Fine` (33632 pts) vs PySCF level=3 (33704 pts) |
| \(E_{\mathrm{RKS}}\) | −74.732038853874 Ha (checked to 1e-6 Ha) |
| Tol | **2e-2 eV/Å²** on fourteen elements |

**Tolerance rationale.** Same algorithm class (FD of analytic forces), but KS
grids are not bit-identical. The grid residual appears as
\(\sim 2\cdot 10^{-3}\) eV/Å on forces and propagates through \(h=10^{-4}\)
Bohr into \(\sim 10^{-2}\) eV/Å² on Hessian elements. The tolerance is
\(2\cdot 10^{-2}\) (2× that floor) and still catches sign/factor errors on
stiff blocks (\(\sim 10^2\) eV/Å²).

**Pinned Cartesian Hessian elements [eV/Å²]** (dense index \(c = 3\cdot\mathrm{atom}+\mathrm{axis}\)):

| Element (row, col) | atoms/axes | Pin [eV/Å²] | Tol |
| ------------------ | ---------- | ----------: | --- |
| \(H_{xx}(0,0)\) | O-x / O-x | −9.632120712096 | 2e-2 |
| \(H_{yy}(1,1)\) | O-y / O-y | +89.527387528595 | 2e-2 |
| \(H_{zz}(2,2)\) | O-z / O-z | +54.829425918251 | 2e-2 |
| \(H_{xx}(0,3)\) | O-x / H1-x | +4.820104284662 | 2e-2 |
| \(H_{xx}(0,6)\) | O-x / H2-x | +4.820104284678 | 2e-2 |
| \(H_{yy}(1,4)\) | O-y / H1-y | −44.758907247881 | 2e-2 |
| \(H_{yz}(1,5)\) | O-y / H1-z | +38.397479554108 | 2e-2 |
| \(H_{yy}(1,7)\) | O-y / H2-y | −44.758906500277 | 2e-2 |
| \(H_{yz}(1,8)\) | O-y / H2-z | −38.397479301244 | 2e-2 |
| \(H_{zz}(2,5)\) | O-z / H1-z | −27.417403943596 | 2e-2 |
| \(H_{yy}(4,4)\) | H1-y / H1-y | +47.406667576594 | 2e-2 |
| \(H_{zz}(5,5)\) | H1-z / H1-z | +26.895192808433 | 2e-2 |
| \(H_{yy}(7,7)\) | H2-y / H2-y | +47.406666805220 | 2e-2 |
| \(H_{zz}(8,8)\) | H2-z / H2-z | +26.895192389626 | 2e-2 |

The Hessian is symmetric (\(\lvert H-H^\top\rvert \le 10^{-8}\)), and the RKS
energy at the restored geometry matches the pin within 1e-6 Ha.

### Performance

Atomiverse `Hessian<RKS>` (18 force evaluations) vs a PySCF loop of
18 RKS analytic gradients (same FD skeleton, \(h=10^{-4}\) Bohr), and vs the
analytic `hessian.RKS`, which is a different algorithm.
Measured with `OMP_NUM_THREADS=8`, Release.

| PySCF calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) | Caveat |
| ---- | -------------------------: | -----------------------: | ----------------------------------------: | ------ |
| FD of analytic RKS gradients | 1.019 | 3.138 | **3.08** | same algorithm class |
| analytic `Hessian().kernel()` | 0.094 | 3.138 | 33.4 | different algorithm |

### Limitations

- **Algorithm:** FD of analytic forces, not analytic CPKS;
  \(O(N_{\mathrm{atoms}})\) SCFs dominate cost.
- **Grid parity:** ATV `Fine` vs PySCF level=3 leaves ~2e-3 eV/Å force
  residual → tol 2e-2 eV/Å² (not 1e-5).
- **Scope gaps:** no RI Hessian; no frequencies/IR from this path; reference
  values cover LSDA only.

### References

- B. G. Johnson, J. A. Pople, P. M. W. Gill, M. J. Frisch, *Chem. Phys. Lett.*
  **220**, 377 (1994) — analytic DFT second derivatives.
- PySCF `hessian.rks` / `grad.rks` — external oracle engines.

## Molecular PW86PBE

Choose `PW86PBE` for original Perdew–Wang 1986 exchange (LibXC 108)
and PBE correlation (130). This pure GGA uses no exact exchange.
Refitted PW86 (144) describes a different functional. On the molecular
grid, the derivative with respect to the squared gradient retains its
analytic limit at zero gradient. The plane-wave mask does not apply.

This example evaluates water with the matched level-3 quadrature.
The analytic forces include the response of the moving grid and its weights.

```python
import molpy
import numpy as np
from atomiverse.scf import RKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

ks = RKS("STO-3G", xc="PW86PBE", tol=1e-12, max_iter=200)
ks.set_grid("Fine")
ks.set_convergence(ks.tol, residual=1e-8)
forces = ks.calc_forces(frame)
print(ks.xc, ks.energy())  # Hartree
print(forces)  # eV/Å
```

For an open shell, pass the same functional name to `UKS` and specify
the two spin populations. The [DFT roadmap](../../roadmap/dft.md)
links the water, triplet oxygen and one-electron hydrogen ion references.

## PW92 correlation alone

Use `xc="PW92"` in molecular `RKS` or `UKS` to isolate the original
Perdew–Wang local correlation (LibXC `LDA_C_PW`, 12). This choice omits
exchange and gradient corrections. It is useful for checking a correlation
contribution. The reported total still includes kinetic, nuclear and
Coulomb terms. PBE uses modified PW92 coefficients.

With the water Frame from the preceding example, run

```python
ks = RKS("STO-3G", xc="PW92", tol=1e-12, max_iter=200)
ks.set_grid("Fine")
ks.set_convergence(ks.tol, residual=1e-8)
ks.calc_energy(frame)
print(ks.energy())  # Hartree
print(ks.calc_forces(frame))  # eV/Å
```

Below a total density of 1e-15 electrons/Bohr³ the contribution vanishes.
At and above that threshold RKS uses the total density directly. UKS
floors each spin density at 1e-15 for evaluating the correlation per electron
and potentials. See the [functional roadmap](../../roadmap/dft.md) for coverage.

To evaluate the same correlation at one point, pass the two spin densities
in electrons/Bohr³. The point evaluator uses the UKS spin floors and returns
energy per volume (Hartree/Bohr³), two spin potentials (Hartree) and three
zero gradient derivatives.

```python
from atomiverse.xc import evaluate_xc

energy_density, va, vb, *_ = evaluate_xc("PW92", 0.4, 0.1)
```

## Semilocal WB97M spin derivatives

The semilocal part of ωB97M depends on the spin densities, gradient
products $\sigma_{st}=\nabla\rho_s\cdot\nabla\rho_t$ and positive kinetic
energy densities $\tau_s=\frac12\sum_i f_{is}|\nabla\psi_{is}|^2$.
Use atomic units (Bohr⁻³, Bohr⁻⁸ and Bohr⁻⁵, respectively). Supply both
`tau_a` and `tau_b` as keywords or the point call raises `ValueError`.

```python
import atomiverse as atv
import numpy as np

g = np.array([0.125, 0.0625, -0.0625])
s = g @ g
point = atv.xc.evaluate_xc("WB97M", 0.25, 0.25, s, s, s, tau_a=0.1875, tau_b=0.1875)
print(point[0], point[4])  # approximately -0.21128948 Ha/Bohr³ and 0 Ha Bohr⁵
```

Scalar and grid calls return eight zeros when the total density is below $10^{-13}$.
Otherwise the kernel raises each spin density to at least $10^{-13}$ and
each $\tau_s$ to at least $10^{-20}$. It floors each $\sigma_{ss}$ at
$(10^{-13})^{8/3}$, then caps it at $8\rho_s\tau_s$ using the screened
values. It limits $|\sigma_{ab}|$ to $(\sigma_{aa}+\sigma_{bb})/2$.

The first value is the energy per volume, $f=(\rho_a+\rho_b)\epsilon$,
using the **original** total density and the screened energy per electron.
The remaining values are analytic partials of the energy density at the
screened point, in input order. They hold the spin channels independent
even at equal spins. The mixed product enters once and its derivative
vanishes for this functional.

The kernel does not differentiate the screening operations. For example,
with densities 0.2 and 0.3, zero gradients and $\tau_b=0$, changing
$\tau_a$ from zero to $10^{-21}$ leaves the energy unchanged. Both inputs
give the same $\tau_a$ partial of approximately $-0.344953$ Ha Bohr².

For many points use `atv.xc.evaluate_xc("WB97M", grid)` with these seven
input rows in a C-contiguous `float64` array of shape `(7, N)`, $N>0$.
Each column of the returned `(8, N)` array follows the tuple order.
Both calls exclude exact exchange and VV10. See the
[Python example](../../user-guide/python.md) and the
[functional roadmap](../../roadmap/dft.md) for coverage.
