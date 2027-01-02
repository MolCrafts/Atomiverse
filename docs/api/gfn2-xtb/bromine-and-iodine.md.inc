## Bromine and iodine

Set `atomic_number` to 35 for Br or 53 for I. Both can occur in the
same molecule with F and Cl. Use the default cluster boundary in
vacuum and leave `spin_scale` at zero. Each heavy halogen contributes
seven electrons and nine orbitals. Br uses 4s, 4p and five empty 4d
polarization functions. I uses 5s, 5p and five empty 5d functions.
The self-consistent D4 dispersion uses Br and HBr as reference systems
for bromine and I and HI for iodine.

For example, this methyl iodide geometry has coordinates in Å. At an
electronic temperature of 300 K, the call returns forces in eV/Å and
stores the Helmholtz free energy in eV and Mulliken charges in e.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 53, 1, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0, 0.08, 1.03, -0.50, -0.57]))
atoms.insert("y", np.array([0, -0.06, 0.06, 0.91, -0.84]))
atoms.insert("z", np.array([0, 2.16, -0.37, -0.33, -0.42]))
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(electronic_temperature=300)
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_charges())
print(forces)
```
