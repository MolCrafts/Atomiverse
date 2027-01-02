## Open-shell molecules

Set `multiplicity` explicitly for a radical. Neutral methyl has seven valence
electrons. The doublet has three doubly occupied orbitals and one singly
occupied orbital. The following example uses a distorted geometry in Å.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array([[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]])
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 1, 1, 1], dtype=np.uint32))
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(charge=0, multiplicity=2)
method.set_convergence(2e-9)
method.set_max_iter(500)
forces = method.calc_forces(frame)
print(method.multiplicity, method.last_energy(), method.last_charges())
print(forces)
```

The total energy is about −96.92237 eV. For triplet O₂ use
`multiplicity=3` with the oxygen geometry. The 12 valence electrons
fill five pairs and two singly occupied orbitals.

For a spin-polarized doublet, replace the constructor in the methyl example
with `atv.semiempirical.GFN2(multiplicity=2, spin_scale=1.0)`. Four alpha
and three beta orbitals relax separately. The energy becomes −97.30786 eV.
The read-only `spin_scale` is a finite dimensionless multiplier. Zero
(the default) shares spatial orbitals and is required for periodic cells.
In C++ use `GFN2{0, 2, DftbBoundary::cluster, 1.0}` in `ATV::cpu::semiempirical`.
