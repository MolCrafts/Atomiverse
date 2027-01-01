# Restricted open-shell Hartree–Fock (ROHF)

Restricted open-shell Hartree–Fock describes a high-spin open-shell state
with one set of spatial MOs split into closed, open and virtual spaces
(\(n_\alpha \ge n_\beta\)). The spin Focks \(F_\alpha,F_\beta\) from the
unrestricted Pople–Nesbet build are coupled into a single effective Fock
\(F_{\mathrm{eff}}\) (PySCF canonical / Guest–Saunders projectors) before one
restricted diagonalization; the energy is the coupling-free Pople–Nesbet
functional on the true spin Focks. The public method is
`cpu::scf::ROHF{basis, n_alpha, n_beta}` (settings
`set_convergence`, `set_max_iter`) with
`calc_energy(frame)` and analytic `calc_forces(frame)`; the nuclear Hessian is the
companion `cpu::scf::Hessian<cpu::scf::ROHF>{rohf}.run(frame)`
(`cpu/scf/response.h`), not a member of the method.

Record of the comparison with the reference program: [`regressions/scf/rohf/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rohf).

## Common setup and oracle

The reference values come from PySCF **2.14.0**. Atomiverse needs a CPU build
with `-DATV_BUILD_HF=ON`. Backends: [Hartree–Fock roadmap](../../roadmap/hartree-fock.md).

## Choosing the open orbitals

ROHF fills the lowest effective orbitals with pairs first. It selects
the remaining single occupations by the expectation of the physical
alpha Fock before DIIS mixing. The common orbitals are stored closed,
open, then virtual, in effective energy order within each group.
At equal alpha scores the earlier effective orbital wins.

For triplet oxygen beside four waters, eight DIIS vectors can leave the
residual above the requested threshold after 200 iterations. Use twelve
for this example.

```python
import molpy
import numpy as np
import atomiverse as atv

# Triplet O₂ beside four waters, in Å.
water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
xyz = np.vstack([[[-4, 0, 0], [-4, 0, 1.2075]], *(water + [4 * i, 0, 0] for i in range(4))])
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for key, values in zip("xyz", xyz.T):
    atoms.insert(key, values.copy())
z = np.array([8, 8] + [8, 1, 1] * 4, dtype=np.uint32)
atoms.insert("atomic_number", z)
atoms.insert("mass", np.where(z == 8, 15.999, 1.008))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

method = atv.scf.ROHF(basis="def2-SVP", n_alpha=29, n_beta=27, tol=1e-12, max_iter=200)
method.set_init_guess("hcore")
method.set_damping(0.0)
method.set_diis(12, start=1)
method.set_convergence(method.tol, residual=1e-8)
forces = method.calc_forces(frame)
if not method.converged():
    raise RuntimeError("ROHF did not converge")
print(method.energy(), forces)  # Hartree and eV/Å
```

## Internal orbital stability

A converged SCF can be a saddle point. Test whether a small real rotation
of the shared spatial orbitals can lower the energy while keeping the
numbers of closed, open and virtual orbitals fixed.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.full(2, 15.999))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))  # Å
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

mf = atv.scf.ROHF("def2-SVP", 9, 7)
mf.set_init_guess("hcore")
mf.set_convergence(1e-11, residual=1e-8)
mf.set_damping(0.0)
mf.set_diis(12, start=1)
mf.calc_energy(frame)
result = atv.scf.Stability(mf).run()
print(result.internal_eigenvalue, result.internal_stable)
```

For this triplet, expect about −0.02541 Ha and `False`. The flag is false
only below −1e-5 Ha. Each call reads the latest converged solution and
leaves the orbitals and Frame unchanged. After changing the Hamiltonian,
converge `mf.calc_energy(frame)` again before calling `run()`, even if
you restore the previous settings. The analysis requires exact
Coulomb and exchange, no continuum solvent and at least one rotation
between differently occupied orbitals. It imposes no point-group
constraint and does not test external instabilities.

The eigenvalue is the minimum second derivative along
\(C\exp(t\kappa)\). Each closed–open, open–virtual or closed–virtual
pair contributes one independent amplitude to \(\sum_{ai} x_{ai}^2=1\).
A closed–virtual rotation enters both spin responses with the same
amplitude. The Hessian uses the two physical spin Focks. The effective
Fock only selects orbitals during SCF. Davidson iteration targets a
residual norm of \(10^{-7}\) Ha.

## References

- R. Seeger & J. A. Pople, *J. Chem. Phys.* **66**, 3045 (1977) — orbital stability.
- C. C. J. Roothaan, *Rev. Mod. Phys.* **32**, 179 (1960) — ROHF.
- Guest & Saunders, *Mol. Phys.* **28**, 819 (1974) — coupling convention.
- J. A. Pople et al., *Int. J. Quantum Chem. Symp.* **13**, 225 (1979) — analytic HF second derivatives.
- Y. Yamaguchi et al., *A New Dimension to Quantum Chemistry* (Oxford, 1994).

## rohf-hessian-o2 — ROHF nuclear Hessian, triplet O₂ / STO-3G {#rohf-hessian-o2}

### Summary

Computes the Cartesian nuclear Hessian
\(\partial^2 E_{\mathrm{ROHF}}/\partial R_i\partial R_j\) by central finite
difference of **analytic** ROHF nuclear forces (not a full three-space ROHF
CPHF). The system is gas-phase triplet O₂ (\(2S=2\), \(n_\alpha=9\),
\(n_\beta=7\)) at HF/STO-3G. `Hessian<ROHF>::run` returns a dense
\(3N\times 3N\) matrix in eV/Å² (`cpu::vib::HessianResult`). The accuracy pin
is a PySCF 2.14.0 FD of analytic ROHF gradients (PySCF has no
`hessian.ROHF`).

### Method

**Forces.** Analytic nuclear gradient from the ROHF Lagrangian
\[
W = O_\alpha F_\alpha O_\alpha + O_\beta F_\beta O_\beta
\]
(`ROHF::calc_forces`). Units on the public path: eV/Å.

**Hessian.** Central FD of analytic forces, step \(h = 10^{-4}\) Bohr
(displaced in Å via CODATA conversion), then symmetrized:
\[
g = -F,\qquad
H_{ij} \approx \frac{g_i(+h\,e_j) - g_i(-h\,e_j)}{2h},
\]
with \(H\) reported in eV/Å². A fresh ROHF SCF runs per displacement (no
DIIS/MO state bleed) — the same algorithm class as the reference.

**Not included.**

- Analytic three-space ROHF CPHF / `hessian.ROHF`-class second derivatives.
- Mass-weighting, frequencies, IR intensities (those live on `vib::Hessian*` /
  RHF analytic Hessian paths).
- RI density fitting, SOSCF, level shift (throw; no silent fallback).

### Implementation

```cpp
// O₂: Z=8, r = 1.2075 Å along z; 20 Å cubic box (gas phase)
ATV::cpu::scf::ROHF rohf{ATV::cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7};
rohf.set_convergence(1e-12);
rohf.set_max_iter(200);

const ATV::cpu::vib::HessianResult res =
    ATV::cpu::scf::Hessian<ATV::cpu::scf::ROHF>{rohf}.run(frame);
// res.hessian: [6,6] dense, eV/Å²; res.n_atoms == 2
// rohf.energy() [Ha] at the restored reference geometry
```

| Path | Role |
| ---- | ---- |
| `rohf.h`, `response.h` | Public `ROHF`, `Hessian<Method>` |
| `src/cpu/scf/response.cpp`, `src/cpu/scf/nuclear_hessian.cpp` | FD-of-forces implementation |
| `hessian_result.h` | `HessianResult` contract |

### Validation (vs PySCF)

Oracle class: central FD of the PySCF **2.14.0** analytic ROHF nuclear
gradient (`mf.nuc_grad_method().kernel()`), \(h=10^{-4}\) Bohr, symmetrized;
units via Atomiverse CODATA factors. PySCF `mf.Hessian()` / `hessian.ROHF`
raises `NotImplementedError`.

| Item | Value |
| ---- | ----- |
| Molecule | O₂, charge 0, spin \(2S=2\) |
| Geometry [Å] | O (0, 0, 0); O (0, 0, 1.2075) |
| Box | 20 Å cubic (does not enter molecular SCF) |
| Basis | STO-3G |
| Angular | PySCF pin: `cart=True` (s/p only; cart ≡ spherical for this basis) |
| SCF | ROHF, `conv_tol = 1e-12` |
| \(E_{\mathrm{ROHF}}\) | −147.632166990682 Ha (checked to 1e-8 Ha) |
| Tol | **1e-5 eV/Å²** on nine elements; off-axis \(\lvert H_{ij}\rvert < 10^{-3}\) |

**Pinned Cartesian Hessian elements [eV/Å²]** (dense index \(c = 3\cdot\mathrm{atom}+\mathrm{axis}\)):

| Element (row, col) | atoms/axes | Pin [eV/Å²] | Tol |
| ------------------ | ---------- | ----------: | --- |
| \(H_{xx}(0,0)\) | O1-x / O1-x | −1.1102153966 | 1e-5 |
| \(H_{yy}(1,1)\) | O1-y / O1-y | −1.1102153968 | 1e-5 |
| \(H_{zz}(2,2)\) | O1-z / O1-z | +135.5737365643 | 1e-5 |
| \(H_{xx}(0,3)\) | O1-x / O2-x | +1.1102153967 | 1e-5 |
| \(H_{yy}(1,4)\) | O1-y / O2-y | +1.1102153968 | 1e-5 |
| \(H_{zz}(2,5)\) | O1-z / O2-z | −135.5737365648 | 1e-5 |
| \(H_{xx}(3,3)\) | O2-x / O2-x | −1.1102153969 | 1e-5 |
| \(H_{yy}(4,4)\) | O2-y / O2-y | −1.1102153968 | 1e-5 |
| \(H_{zz}(5,5)\) | O2-z / O2-z | +135.5737365643 | 1e-5 |

The Hessian is symmetric (\(\lvert H-H^\top\rvert \le 10^{-8}\)), and the ROHF
energy at the restored geometry matches the pin within 1e-8 Ha.

### Performance

PySCF 2.14.0 has no analytic ROHF Hessian, so there is no timing comparison. The
cost is one ROHF solve and one gradient per displacement, \(6N\) in total.

### Limitations

- **Algorithm:** FD of analytic forces, not analytic ROHF CPHF;
  \(O(N_{\mathrm{atoms}})\) SCFs dominate cost.
- **Scope gaps:** no RI Hessian; no frequencies/IR from this path; SOSCF and
  level shift throw on ROHF.
