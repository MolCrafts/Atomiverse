# Generalized Hartree–Fock (GHF)

Generalized Hartree–Fock lets each spinor mix \(\alpha\) and \(\beta\)
components, so noncollinear spin arrangements are reachable that no UHF
(collinear) determinant can represent. The real two-component method is
`cpu::scf::GHF{basis, n_electrons}` (settings `set_convergence`, `set_max_iter` and
`set_guess_spin_rotation` for a per-atom Néel guess); `calc_energy(frame)` gives the
energy and `calc_forces(frame)` returns a `cpu::scf::GradientResult` (energy [eV],
forces [eV/Å]). Complex spinor variants are `cpu::scf::ComplexGHF` (`cpu::Driver<scf::Phase>` + `cpu::HF`) and
Dirac–Hartree–Fock `cpu::scf::DHF` (`cpu::Driver<scf::Phase>` + `cpu::HF`).

## Energy and forces from one solve

This example uses a spin-free Hamiltonian and real spinors. For equilateral
H₃ the three localized spins start 120° apart. A zero rotation can leave
the solver at a collinear stationary point even when the energy converges.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 1.0, 0.5]))
atoms.insert("y", np.array([0.0, 0.0, np.sqrt(3) / 2]))
atoms.insert("z", np.zeros(3))
atoms.insert("mass", np.full(3, 1.008))
atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

ghf = scf.GHF("STO-3G", n_electrons=3, spin_rotation=2 * np.pi / 3, tol=1e-12, max_iter=200)
ghf.set_init_guess("hcore")
ghf.set_convergence(ghf.tol, residual=1e-8)
ghf.set_damping(0.7)
ghf.set_diis(6, start=5)
forces = np.asarray(ghf.calc_forces(frame))
assert ghf.converged()
assert np.linalg.norm(ghf.spin_density_block("alpha", "beta")) > 0.1
print(ghf.energy(), frame.meta["energy"], forces)
```

`energy()` returns Hartree. With electronic units, the Frame holds eV
and its `fx`, `fy`, `fz` columns match the returned forces in eV/Å.
Multiply those forces by 0.529177210903 / 27.211386245988 to obtain
Ha/Bohr. The nuclear gradient has the opposite sign.

## Direct complex spinor energy

Use `atv.scf.ComplexGHF` for one-electron spin–orbit coupling in a
contracted Gaussian basis. This example computes the total energy of
neutral HCl at 1.275 Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([17, 1], dtype=np.uint32))
atoms.insert("mass", np.array([35.45, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.275]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

method = atv.scf.ComplexGHF("6-31G*", charge=0, tol=1e-11, max_iter=100, x2c=True, residual=1e-8)
result = method.calc_energy(frame)
print(result.energy_ha, result.iterations, frame.meta["energy"])
```

The result and the read-only `method.energy` are in Hartree, including
nuclear repulsion. The Frame receives the energy in its own units (eV
above). Supply the whole molecule. Each call starts from the core
Hamiltonian and clears the J/K and mixing histories. The method provides
energy only. X2C-1e requires an all-electron basis and a full-rank
metric. The spinor integral accepts shells through g (l = 4) and rejects
higher angular momenta. The HCl energy check uses shells through d.
The g-shell check covers the integral alone. Set `x2c=False` to use the nonrelativistic core \(T+V\) in both
spin channels.

The overlap is \(\operatorname{diag}(S,S)\). Each of the lowest occupied
spinors contributes one electron. With all alpha AOs first, write
\(P=\begin{pmatrix}A&B\\ B^\dagger&D\end{pmatrix}\).
The spatial Coulomb interaction remains nonrelativistic for both cores.
For real integrals \(g=(ij|kl)\),

\[
 J[X]_{kl}=\sum_{ij}g X_{ji},\qquad K[X]_{il}=\sum_{jk}g X_{jk}.
\]

The two diagonal Coulomb blocks equal \(J[A+D]\) and the other two
vanish. Exchange acts on each block separately. Pair interchange gives
\(K[X^T]=K[X]^T\), while \(J[X^T]=J[X]\). For Hermitian \(H\), the
symmetric and antisymmetric parts of \(K[\Re H+\Im H]\) therefore recover
the real and imaginary parts of \(K[H]\). One screened integral pass
contracts four real densities from \(A+D,A-D,\Re B,\Im B\). The first two
use this packing. The last two retain both orientations of \(B\).

After the first build the direct engine contracts density changes and adds
them to the previous potentials. For fixed shell size and thread count,
pair data, density histories, eight CDIIS pairs and X2C matrices require
quadratic storage in the spatial AO count. A bounded queue feeds worker
tiles. The engine retains frequently needed shell quartets within a byte
budget equal to the eight CDIIS pairs. It ranks shell pairs by primitive
work per Cartesian value, weighted by the Schwarz bound, and evaluates
each retained quartet on first use. Other quartets stream from the shells
on each pass. The unscreened contraction can still take quartic work.

With the spinor matrices \(F=h+J-K\), the energy is
\(E=E_{\rm nuc}+\frac12\Re\operatorname{Tr}[P(h+F)]\).
Convergence requires two successive energy changes below `tol` and
\(\|C_{\rm virt}^\dagger F C_{\rm occ}\|_F\) below `residual`, both in
Hartree. The residual uses the unmixed Fock and the orbitals that produced
its density. Omitting `residual` sets it to the square root of `tol`.
Exhausting `max_iter` raises `RuntimeError`.

## References

- H. Fukutome, Int. J. Quantum Chem. **20**, 955 (1981), DOI 10.1002/qua.560200502
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*, §9–10
- P. Pulay, Mol. Phys. **17**, 197 (1969) (Pulay forces)

## ghf-grad-h3-sto3g — GHF analytic gradient, equilateral H₃ / STO-3G {#ghf-grad-h3-sto3g}

Real two-component GHF **nuclear forces** on the noncollinear Néel solution of
frustrated H₃.

### Theory

On the spin-frustrated equilateral H₃ triangle the lowest GHF solution is a
coplanar 120° Néel arrangement. This section pins the **analytic**
\(\partial E/\partial R\) of that density (spinor energy-weighted density +
unsymmetrized exchange blocks). A UHF gradient at a collinear saddle is a
different surface and is not the oracle.

PySCF 2.15.1 evaluates the gradient with `GHF.nuc_grad_method().kernel()`.
The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/ghf/REFERENCE.md) keeps the
PySCF 2.14.0 integral comparison separately.

### Practice

```cpp
// equilateral side 1.0 Å in the xy-plane; 20 Å cubic box
cpu::scf::GHF ghf{cpu::scf::BasisSet::STO3G, /*n_electrons=*/3};
ghf.set_convergence(1e-12);
ghf.set_max_iter(200);
ghf.set_guess_spin_rotation(2.0 * M_PI / 3.0);   // 120° Néel guess
const cpu::scf::GradientResult res = ghf.calc_forces(frame);  // energy [eV], forces [eV/Å]
```

### Results

#### Accuracy

Pinned analytic gradient dE/dR [Ha/Bohr]:

| Atom | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| H (0) | +9.473114123e-02 | +5.469304989e-02 | 0 |
| H (1) | −9.473114123e-02 | +5.469304989e-02 | 0 |
| H (2) | 0 | −1.093860998e-01 | 0 |

| Check | Tol |
| ----- | --- |
| Element-wise vs analytic pin | **1e-6 Ha/Bohr** |
| Translational invariance \(\lvert\sum_A F_A\rvert\) | 1e-8 Ha/Bohr |
| Energy \(E_{\mathrm{GHF}}\) | −1.34044034354119 Ha |
