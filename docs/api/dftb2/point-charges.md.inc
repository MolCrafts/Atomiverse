## Molecular point charges

Use fixed point charges to represent the electrostatic field of a molecular
environment. Supply one Cartesian position in Å and one signed charge in e
per site, regardless of Frame units. The method copies the inputs. Each site
must be distinct from all other sites and from every atom.

For example, with a water molecule near the origin in an electronic Frame,
place a positive and a negative charge nearby. Move the positive charge and
repeat the calculation.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
for x in (2.7, 3.4):
    method.set_point_charges([[x, -0.55, 1.2], [-1.4, 2.1, -0.85]], [0.4, -0.3])
    atom_forces = method.calc_forces(frame)
    site_forces = method.last_point_charge_forces()
    print(method.last_energy(), method.last_charges(), atom_forces, site_forces)
method.set_point_charges([], [])
```

Read the inputs through `point_charge_positions` and `point_charges`.
The site forces follow input order and use the same units as the atomic
forces (eV/Å here). The result is empty after an energy-only call, after
changing the sites or after clearing them with two empty sequences.

During SCC a site of charge \(q_i\) contributes the electron potential
\(-k_e q_i/r_{Ai}\) at atom \(A\). The embedding energy is
\(k_e\sum_{Ai} Q_A q_i/r_{Ai}\) for net Mulliken charges \(Q_A\).
The molecule and sites feel opposite total forces from this interaction.
There is no site-site term. The potential updates when atoms move and adds
to any uniform field and sampled potential. Frame strain holds the external
positions fixed. Use a cluster without long-range exchange. With post-SCC
`u_eff`, only the energy is available.

When mounting the method in a driver, register a full neighbor list that
covers the molecule. External sites stay outside the Frame and do not
change the atom count or the molecular charge.
