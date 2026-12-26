"""Pin Gaussian stockholder charges using PySCF's atomic HF guesses."""

import numpy as np
import pyscf
from pyscf import dft, gto
from pyscf.scf import hf, hirshfeld

version = f"PySCF {pyscf.__version__}"
print(version, "analytic H, He, H2: 0 0 (0, 0)")
for n in (2, 3, 4):
    print(version, f"analytic N={n}: {1 - n / 8} {2 - 7 * n / 8}")

mol = gto.M(
    atom="H 0 0 0; He 2 0 0",
    unit="Bohr",
    spin=1,
    basis={"H": [[0, [0.5, 1.0]]], "He": [[0, [1.0, 1.0]]]},
    verbose=0,
)
s = mol.intor_symmetric("int1e_ovlp")
guess = hf.init_guess_by_atom(mol)
np.testing.assert_allclose(guess, np.diag([1, 2]), atol=1e-14, rtol=0)
points = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [0.0, 1, 2]])
ao = dft.numint.eval_ao(mol, points)
for i, beta in enumerate((1, 2)):
    r2 = np.sum((points - mol.atom_coord(i)) ** 2, axis=1)
    density = (beta / np.pi) ** 1.5 * np.exp(-beta * r2)
    np.testing.assert_allclose(ao[:, i] ** 2, density, rtol=1e-13, atol=0)
    print(version, f"atom {i} electrons {(guess @ s)[i, i]:.17g}")

p = np.array([[1.2, 0.25], [0.25, 1.8]])
p *= 3 / np.trace(p @ s)
print(version, "P", *(f"{x:.17g}" for x in p.flat))
last = None
for level in (3, 5, 7, 9):
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.cutoff = 1e-30
    grid.prune = None
    q = hirshfeld.hirshfeld_charges(mol, p, grids=grid)
    print(version, f"level={level} points={grid.size}", *(f"{x:.17g}" for x in q))
    if last is not None:
        delta = np.max(np.abs(q - last))
    last = q
assert delta <= 1e-10
