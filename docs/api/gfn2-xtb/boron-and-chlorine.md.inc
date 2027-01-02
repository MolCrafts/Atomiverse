## Boron and chlorine

For B and Cl, use the default cluster boundary, no solvent and
`spin_scale=0`. Boron contributes three electrons in four orbitals
(one 2s and three 2p). Chlorine contributes seven electrons and adds
five 3d polarization functions to its 3s and 3p basis.

This distorted BF₂Cl molecule has 24 valence electrons. The output lists
the energy in eV, Mulliken charges in e and signed forces in eV/Å.
The second row gives the force on Cl.

```python
import atomiverse as atv
import molpy
import numpy as np

bf2cl = molpy.Frame()
bf2cl.meta["units_style"] = "electronic"
bf2cl.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([5, 17, 9, 9], dtype=np.uint32))
atoms.insert("mass", np.array([10.81, 35.453, 18.998403163, 18.998403163]))
atoms.insert("x", np.array([0.03, 1.76, -0.74, -0.58]))
atoms.insert("y", np.array([-0.02, 0.17, 1.09, -1.23]))
atoms.insert("z", np.array([0.06, -0.11, 0.19, -0.09]))
bf2cl["atoms"] = atoms

gfn2 = atv.semiempirical.GFN2()
forces = gfn2.calc_forces(bf2cl)
print(gfn2.last_energy(), gfn2.last_charges())
print(forces)
```
