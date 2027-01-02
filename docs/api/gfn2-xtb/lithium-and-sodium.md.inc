## Lithium and sodium

Neutral Li and Na each contribute one valence electron. Li uses 2s and
2p shells and Na uses 3s and 3p shells. Both have four spatial orbitals,
including the empty p shell of the free atom.

For LiH or NaH, use the default neutral singlet. For a water molecule
bound to Li⁺ or Na⁺, set the charge of the whole cluster to +1 e. Include
water explicitly in the Frame. Keep the cluster boundary and
`spin_scale=0`. The continuum solvent fits do not include Li or Na.

This example places Na⁺ near the oxygen of a water molecule. Positions
are in Å. Results follow the input atom order.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([11, 8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([2.35, 0.0, -0.59, -0.61]))
atoms.insert("y", np.array([0.17, 0.0, 0.76, -0.71]))
atoms.insert("z", np.array([-0.12, 0.0, 0.03, 0.09]))
frame["atoms"] = atoms

method = atv.semiempirical.GFN2(charge=1)
forces = method.calc_forces(frame)
print("Energy [eV]", method.last_energy())
print("Mulliken charges [e]", method.last_charges())
print("Forces [eV/Å]", forces)
```
