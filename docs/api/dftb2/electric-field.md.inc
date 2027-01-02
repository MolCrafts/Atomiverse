## Molecular electric field

For a cluster, pass the Cartesian field in V/Å to `set_electric_field`.
This unit is independent of the Frame units. For example, to compare
opposite fields along the z axis on the same molecular Frame, use

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
for ez in (0.05, -0.05, 0.0):
    method.set_electric_field((0.0, 0.0, ez))
    forces = method.calc_forces(frame)
    print(method.last_energy(), method.last_charges(), forces)
```

The zero vector restores the default field-free calculation. Each iteration
couples the field to the Mulliken dipole through
\(-\sum_A Q_A \mathbf E\cdot\mathbf R_A\), where \(Q_A\) is the net atomic
charge. The potential vanishes at the Cartesian origin. Keep the same origin
when comparing energies of ions. Translating a molecule of total charge \(Q\)
by \(\mathbf d\) changes the energy by \(-Q\mathbf E\cdot\mathbf d\).
A uniform field exerts a total force of \(Q\mathbf E\).
