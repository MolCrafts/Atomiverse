# Unrestricted Kohn–Sham DFT (UKS)

Unrestricted Kohn–Sham DFT uses separate \(\alpha\)/\(\beta\) spatial MOs and
densities (\(n_\alpha \neq n_\beta\) for open shells) with an
exchange–correlation functional integrated on a molecular quadrature grid.
The public method is `cpu::scf::UKS{basis, n_alpha, n_beta, xc}` (settings
`set_convergence`, `set_max_iter`, `set_grid`, …) with `calc_energy(frame)` and analytic
`calc_forces(frame)`; the nuclear Hessian is the companion
`cpu::scf::Hessian<cpu::scf::UKS>{uks}.run(frame, &guess)`
(`cpu/scf/response.h`).

For linear-response excitations see [scf-tddft.md](scf-tddft.md). Atomiverse
needs a CPU build with `-DATV_BUILD_HF=ON`.

Record of the comparison with the reference program: [`regressions/scf/uks/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uks).

## M06-2X for the OH doublet

Use five alpha electrons and four beta electrons for neutral OH.
M06-2X uses both spin densities and both orbital kinetic energy
densities, with 54% exact exchange in each spin channel. The analytic
forces include the response of the molecular quadrature grid.

At grid points where one spin density is at or below $10^{-15}$ electrons/Bohr³,
M06-2X omits that spin’s semilocal exchange and same-spin correlation.
Opposite-spin correlation still uses the floored density, so its derivatives
can be nonzero even for an empty spin channel. For floored densities
with $2 n_{\min}/(n_\alpha+n_\beta) \le 2^{-52}$, the spin interpolation
holds the minority power fixed and omits the minority contribution to
the polarized reference in the opposite-spin term. This fractional cutoff
leaves same-spin correlation active above the absolute density floor.

The two π orbitals are degenerate about the bond axis. On a finite
angular grid, different orientations of the occupied beta orbital
can give slightly different stationary energies and forces. When comparing
calculations, match the orbital orientation and compare the energy and
forces from the same stationary solution. Check angular convergence
by increasing the number of Lebedev points per shell.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
bohr = np.array([[0, 0, 0], [0, 0, 1.83]])
for axis, column in zip("xyz", bohr.T, strict=True):
    atoms.insert(axis, column / 1.8897261245650618)
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
frame["atoms"] = atoms

method = atv.scf.UKS("def2-SVP", 5, 4, xc="M06-2X", tol=1e-11, max_iter=200)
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

## Vertical excitation with frozen IMOM

For a single alpha excitation, choose an occupied and a virtual orbital
by their zero-based indices in the ground-state alpha spectrum. This
water example promotes the highest occupied orbital to the lowest
unoccupied orbital at fixed geometry.

```python
import molpy
import numpy as np
from atomiverse.scf import UKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [0.754, 0.0, 0.582], [-0.779, 0.0, 0.612]])  # Å
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
method = UKS("STO-3G", 5, 5, "LSDA", tol=1e-12, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8)
method.set_convergence(method.tol, residual=1e-8)
result = method.delta_scf(frame, from_mo=4, to_mo=5)
print(result.e_ground, result.e_excited)  # Hartree
print(result.delta_e_ev, frame.meta["energy"])  # gap and excited energy in eV
print(method.occupations_alpha, method.occupations_beta)
```

Each call starts a fresh ground-state calculation. The initial maximum
overlap method (IMOM) freezes the promoted alpha and unchanged beta
occupied spaces as references. Both spin densities relax. At each
iteration the orbitals with the largest projections onto their spin
reference are occupied. Final MO indices can change as levels reorder.

Inspect `result.particle_character` and `result.hole_character` for the
projections of the original particle and hole onto the final occupied
alpha space. The method rejects nonconvergence, a nonpositive gap or a
particle projection no larger than the hole projection. These checks
cannot uniquely identify a state in a degenerate manifold. The excited
determinant can mix spin states. Use `method.spin_square()` to check it.

## Semilocal optB88 for triplet oxygen

`OptB88VdW` selects optB88 exchange and original PW92 local correlation
(LibXC 139 and 12). The molecular energy excludes nonlocal vdW-DF
correlation, dispersion corrections and exact exchange. `Fine`, the
default, is the level-3 grid.

Both the energy and orbital-gradient criteria must pass for convergence.

```python
import molpy
import numpy as np
from atomiverse.scf import UKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]])  # Å
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
frame["atoms"] = atoms
method = UKS(basis="STO-3G", xc="OptB88VdW", n_alpha=9, n_beta=7, tol=1e-12, max_iter=200)
method.set_grid("Fine")
method.set_init_guess("minao")
method.set_damping(0.0)
method.set_diis(8, start=1)
method.set_convergence(method.tol, residual=1e-8)
forces = method.calc_forces(frame)
print(method.energy(), forces)  # Hartree and eV/Å
```

For energy alone, call `method.calc_energy(frame)` and read `method.energy()`.

## uks-hessian-o2-sto3g — UKS nuclear Hessian, O₂ / LSDA / STO-3G {#uks-hessian-o2-sto3g}

### Cartesian Hessian in Python

Use a tight SCF tolerance because the gradient difference is divided by
twice the displacement (0.0001 Bohr). This example computes the full
6 × 6 energy Hessian in eV/Å².

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]])
for axis, name in enumerate("xyz"):
    atoms.insert(name, xyz[:, axis].copy())
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
frame["atoms"] = atoms

ks = scf.UKS("STO-3G", 9, 7, "LSDA", tol=1e-12, max_iter=200)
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

Triplet oxygen can converge to different electronic states. Check that
the reference energy is near −147.193805922283 Hartree for this geometry.
The minimum above uses the explicit MINAO guess. Displacements start
from its two converged spin densities.

### Summary

Computes the Cartesian nuclear Hessian
\(\partial^2 E_{\mathrm{UKS}}/\partial R_i\partial R_j\) by central finite
difference of **analytic** UKS nuclear forces (KS gradient with grid-response
XC), not a full UCPKS closed form. The system is gas-phase triplet O₂
(\(2S=2\), \(n_\alpha=9\), \(n_\beta=7\)), LSDA (Slater–VWN5) / STO-3G; the
result is a dense \(3N\times 3N\) matrix in eV/Å² (`cpu::vib::HessianResult`).
The C++ example below uses a ROKS density warm-start. The accuracy pin is a PySCF 2.14.0
FD of analytic UKS gradients (same algorithm class).

### Method

**Energy.** LSDA = Slater exchange + VWN5 correlation. XC is integrated on a
molecular grid (`GridLevel::Fine` for the comparison with PySCF).

**Forces.** Analytic nuclear gradient from the unrestricted KS Lagrangian /
energy-weighted density path, including semi-local XC and Becke grid-response
terms (`UKS::calc_forces`). Public units: eV/Å.

**Hessian.** Central FD of analytic forces, step \(h = 10^{-4}\) Bohr
(displaced in Å via CODATA conversion), then symmetrized:
\[
g = -F,\qquad
H_{ij} \approx \frac{g_i(+h\,e_j) - g_i(-h\,e_j)}{2h},
\]
with \(H\) reported in eV/Å². A fresh UKS SCF runs per displacement (no
DIIS/MO state bleed); displaced SCFs warm-start from the reference spin
densities captured after the converged reference SCF. For \(N=2\) atoms this
is \(2\times 3N = 12\) force evaluations (plus the reference SCF) — the same
algorithm class as the reference and as `Hessian<RKS>` / `Hessian<ROHF>`.

**Multi-minima.** Cold UKS (Hcore) on triplet O₂ often lands on a higher
local solution. The example warm-starts UKS from ROKS \(\alpha\)/\(\beta\)
densities so the reference matches the PySCF UKS minimum used for the pin.

**Not included.**

- Analytic UCPKS / PySCF `hessian.UKS` closed form with nuclear XC second
  derivatives (ALDA/response pieces are exercised by UKS TDA/TDDFT).
- Mass-weighting, frequencies, IR intensities (those live on `vib::Hessian*` /
  RHF analytic Hessian paths).
- Density-fitting RI Hessian (throws; no silent fallback).
- Hybrid functionals in the reference values (LSDA only).

### Implementation

ROKS warm-start → UKS Hessian:

```cpp
// O₂: Z=8, r = 1.2075 Å along z; 20 Å cubic box (gas phase)
ATV::cpu::scf::ROKS roks{ATV::cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7, ATV::cpu::xc::XCType::LSDA};
roks.set_convergence(1e-12);
roks.set_max_iter(200);
roks.set_grid(ATV::cpu::scf::GridLevel::Fine);
roks.calc_energy(frame);

using Spin = ATV::cpu::scf::SlaterDeterminant::Spin;
ATV::cpu::scf::SCFInitialGuess guess;
guess.P_alpha = roks.determinant().density(Spin::alpha);
guess.P_beta = roks.determinant().density(Spin::beta);
guess.has_alpha = true;
guess.has_beta = true;

ATV::cpu::scf::UKS uks{ATV::cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7, ATV::cpu::xc::XCType::LSDA};
uks.set_convergence(1e-12);
uks.set_max_iter(200);
uks.set_grid(ATV::cpu::scf::GridLevel::Fine);

const ATV::cpu::vib::HessianResult res =
    ATV::cpu::scf::Hessian<ATV::cpu::scf::UKS>{uks}.run(frame, &guess);
// res.hessian: [6,6] dense, eV/Å²; res.n_atoms == 2
// uks.energy() [Ha] at the restored reference geometry
```

| Path | Role |
| ---- | ---- |
| `uks.h`, `response.h` | Public `UKS`, `Hessian<Method>` |
| `src/cpu/scf/response.cpp`, `src/cpu/scf/nuclear_hessian.cpp` | FD-of-forces implementation |
| `hessian_result.h` | `HessianResult` contract |

### Validation (vs PySCF)

Oracle class: central FD of the PySCF **2.14.0** analytic UKS nuclear
gradient (`mf.nuc_grad_method().kernel()`), \(h=10^{-4}\) Bohr, symmetrized;
units via Atomiverse CODATA factors (`kHartreeInEv = 27.211386245988`,
`kBohrInAngstrom = 0.529177210903`). PySCF analytic
`hessian.uks.Hessian(mf).kernel()` is a **different** algorithm (closed form)
and is recorded only as a cross-check (max element abs vs the FD Hessian
\(\lesssim 3.44\cdot 10^{-2}\) eV/Å²; analytic stretch
\(H_{zz}(0,0)\approx 128.490\) vs FD \(128.456\) eV/Å²).

| Item | Value |
| ---- | ----- |
| Molecule | O₂, charge 0, spin \(2S=2\) (\(n_\alpha=9\), \(n_\beta=7\)) |
| Geometry [Å] | O (0, 0, 0); O (0, 0, 1.2075) |
| Box | 20 Å cubic (does not enter molecular SCF) |
| Basis | STO-3G |
| Angular | PySCF pin: `cart=True` (s/p only; cart ≡ spherical for this basis) |
| SCF | UKS, `xc = "LDA,VWN"`, `conv_tol = 1e-12` |
| Grid | ATV `Fine` vs PySCF level=3 (not bit-identical) |
| Warm-start | ROKS densities → `SCFInitialGuess` for UKS |
| \(E_{\mathrm{UKS}}\) | −147.193805922283 Ha (checked to 1e-6 Ha) |
| Tol | **2e-2 eV/Å²** on nine elements; off-axis \(\lvert H_{ij}\rvert < 10^{-2}\) |

**Tolerance rationale.** Same algorithm class (FD of analytic forces), but KS
grids are not bit-identical. The grid residual appears as \(\sim 10^{-3}\)
eV/Å on forces and propagates through \(h=10^{-4}\) Bohr into
\(\sim 10^{-2}\) eV/Å² on Hessian elements — the same floor as
[`rks-hessian-h2o-sto3g`](scf-rks.md#rks-hessian-h2o-sto3g). The tolerance is
\(2\cdot 10^{-2}\) (2× that floor) and still catches sign/factor errors on
stiff stretch blocks (\(\sim 10^2\) eV/Å²).

**Pinned Cartesian Hessian elements [eV/Å²]** (dense index \(c = 3\cdot\mathrm{atom}+\mathrm{axis}\)):

| Element (row, col) | atoms/axes | Pin [eV/Å²] | Tol |
| ------------------ | ---------- | ----------: | --- |
| \(H_{xx}(0,0)\) | O1-x / O1-x | −6.951874310841 | 2e-2 |
| \(H_{yy}(1,1)\) | O1-y / O1-y | −6.951874310747 | 2e-2 |
| \(H_{zz}(2,2)\) | O1-z / O1-z | +128.455930123774 | 2e-2 |
| \(H_{xx}(0,3)\) | O1-x / O2-x | +6.951874311534 | 2e-2 |
| \(H_{yy}(1,4)\) | O1-y / O2-y | +6.951874311029 | 2e-2 |
| \(H_{zz}(2,5)\) | O1-z / O2-z | −128.455930112985 | 2e-2 |
| \(H_{xx}(3,3)\) | O2-x / O2-x | −6.951874311765 | 2e-2 |
| \(H_{yy}(4,4)\) | O2-y / O2-y | −6.951874311352 | 2e-2 |
| \(H_{zz}(5,5)\) | O2-z / O2-z | +128.455930103923 | 2e-2 |

Off-axis elements are numerically zero on this collinear geometry
(\(\lesssim 10^{-8}\) eV/Å² in the PySCF FD Hessian). The Hessian is symmetric
(\(\lvert H-H^\top\rvert \le 10^{-8}\)), and the UKS energy at the restored
geometry matches the pin within 1e-6 Ha.

### Performance

Atomiverse `Hessian<UKS>` (12 force evaluations after ROKS
warm-start + reference) vs a PySCF loop of 12 UKS analytic gradients (same FD
skeleton, \(h=10^{-4}\) Bohr), and vs the analytic `hessian.UKS`, which is a
different algorithm. Measured with
`OMP_NUM_THREADS=8`, `OMP_PROC_BIND=close`, Release; median of 3 runs.

| PySCF calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) | Caveat |
| ---- | -------------------------: | -----------------------: | ----------------------------------------: | ------ |
| FD of analytic UKS gradients | 0.894 | 1.904 | **2.13** | same algorithm class |
| analytic `hessian.UKS` | 0.177 | 1.904 | 10.8 | different algorithm |

### Limitations

- **Algorithm:** FD of analytic forces, not analytic UCPKS;
  \(O(N_{\mathrm{atoms}})\) SCFs dominate cost.
- **Grid parity:** ATV `Fine` vs PySCF level=3 leaves ~1e-3 eV/Å force
  residual → tol 2e-2 eV/Å² (not 1e-5).
- **Multi-minima:** cold UKS on O₂ needs a ROKS (or equivalent) density
  warm-start to hit the pin minimum.
- **Scope gaps:** no RI Hessian; no frequencies/IR from this path; reference
  values cover LSDA only.

### References

- B. G. Johnson, J. A. Pople, P. M. W. Gill, M. J. Frisch, *Chem. Phys. Lett.*
  **220**, 377 (1994) — analytic DFT second derivatives.
- Y. Yamaguchi et al., *A New Dimension to Quantum Chemistry* (Oxford, 1994) —
  unrestricted Hessian framework.
- PySCF `hessian.uks` / `grad.uks` — external oracle engines.
