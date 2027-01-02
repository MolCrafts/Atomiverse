## Molecular ions with 3ob {#ionic-3ob}

Set `boundary=se.DftbBoundary.cluster` and give the total charge in elementary
charges. Positive charge removes electrons. Negative charge adds them.
For example, HCOO⁻ has 17 neutral valence electrons and gains one to
make nine occupied orbitals at 0 K.

```python
import atomiverse as atv
import molpy
import numpy as np

se = atv.semiempirical
xyz = np.array([[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]])
atoms = {"atomic_number": np.array([6, 8, 8, 1], dtype=np.uint32)}
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms[axis] = column.copy()
frame = molpy.Frame({"atoms": atoms})
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, charge=-1)
method.set_convergence(1e-11)
method.set_max_iter(300)
forces = method.calc_forces(frame)
print(method.last_energy(), forces)  # eV and eV/Å
print(method.last_charges().sum(), method.last_electron_count())  # −1 and 18
```

For H, C, N and O the neutral valences are 1, 4, 5 and 6. The singlet
electron count \(N = \sum_A v_A - Q\) must be even and between zero and
twice the number of orbitals, inclusive. The initial populations scale
with valence to sum to \(N\). The gross charge \(q_A = v_A - p_A\) uses the
original neutral valence and the converged Mulliken population \(p_A\).

Set `electronic_temperature` in kelvin at construction for Fermi filling.
At fixed charge and temperature, `last_energy()` gives the free energy
\(F = U - TS\) and forces are its negative gradient. Read \(U\) with
`last_internal_energy()`.
