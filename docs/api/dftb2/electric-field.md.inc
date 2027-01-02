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

The zero vector switches off the uniform field. Each iteration
couples the field to the Mulliken dipole through
\(-\sum_A Q_A \mathbf E\cdot\mathbf R_A\), where \(Q_A\) is the net atomic
charge. The potential vanishes at the Cartesian origin. Keep the same origin
when comparing energies of ions. Translating a molecule of total charge \(Q\)
by \(\mathbf d\) changes the energy by \(-Q\mathbf E\cdot\mathbf d\).
A uniform field exerts a total force of \(Q\mathbf E\).

### Sampled electron potential

For a nonuniform field, supply the potential energy of **one electron** at
each atom. A negative value attracts electrons. Use eV for the `N` values
and eV/Å for the optional `N × 3` Cartesian gradients, in any Frame unit
style. Both arrays follow the current atom rows. The method copies the
samples and holds them fixed during SCC. Resample after moving atoms or
changing their order, including each displacement in a finite difference.

This water example samples \(V(x,z)=0.10x+0.03z^2\) in eV with coordinates
in Å. Its gradient is \((0.10,0,0.06z)\) in eV/Å.

```python
import atomiverse as atv
import molpy
import numpy as np

x = np.array([0.0, 0.757, -0.742])
z = np.array([0.0, 0.586, 0.612])
atoms = {"atomic_number": np.array([8, 1, 1], dtype=np.uint32),
         "x": x, "y": np.array([0.0, 0.0, 0.062]), "z": z}
frame = molpy.Frame({"atoms": atoms})
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "electronic"

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
potential = 0.10 * x + 0.03 * z**2
gradient = np.column_stack((np.full_like(x, 0.10), np.zeros_like(x), 0.06 * z))
method.set_external_potential(potential, gradient)
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_charges(), forces)
method.set_external_potential(None)
```

With net Mulliken charge \(Q_A\), the external energy is
\(-\sum_A Q_A V_A\). The shift of a Hamiltonian element between atoms
\(A,B\) is \(S_{\mu\nu}(V_A+V_B)/2\) in each spin channel. The overlap
derivative uses that shift. The direct force is \(Q_A\nabla V_A\) and
also contributes to the virial. Sampling \(V_A=\mathbf E\cdot\mathbf R_A\)
with gradient \(\mathbf E\) reproduces the uniform field. If both are set,
their contributions add.

- For MD, set the samples before the first run. The driver keeps atoms in
  input order when rebuilding the neighbor list. It does not resample the
  potential as atoms move.
- For energy, charges or a TD-DFTB reference, `set_external_potential(potential)`
  suffices. This call removes any previous gradients. For forces or stress,
  pass gradients explicitly, even when all components are zero.
- Read the samples through `external_potential` and `external_potential_gradient`.
  Pass `None` (C++ `std::nullopt`) to clear both. A uniform field stays active
  until you set it to zero.
- Use a cluster without long-range exchange. The post-SCC `u_eff`
  correction supports energy only with sampled potentials. For backend
  availability see the [semiempirical roadmap](../../roadmap/semiempirical.md).
