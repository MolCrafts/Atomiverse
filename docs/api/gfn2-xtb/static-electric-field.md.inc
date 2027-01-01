## Static electric field

Use the same isolated molecule and Frame as above. Supply a
finite Cartesian field in atomic units \(E_h/(e\,a_0)\), independent of the
Frame units. Each call replaces the previous field. Changing it clears
the method's last results and SCC diagnostics. A nonzero field requires
the cluster boundary because its linear potential is not periodic.

```python
method.set_max_iter(250)
method.set_electric_field((0.001, 0.0, 0.0))
forces_in_field = method.calc_forces(frame)
energy_in_field = method.last_energy()
print(method.electric_field, forces_in_field)
method.set_electric_field((0.0, 0.0, 0.0))
method.calc_energy(frame)
print("Relaxed energy shift (eV)", energy_in_field - method.last_energy())
```

The field couples to the Mulliken charges \(q_A\) and local electronic
dipoles \(\boldsymbol\mu_A\) at each SCC iteration. In atomic units the
extra energy is

\[
E_{\rm field}=-\mathbf F\cdot\sum_A(q_A\mathbf R_A+\boldsymbol\mu_A).
\]

Positions \(\mathbf R_A\) are measured in Bohr from the input coordinate
origin. Translating a molecule of net charge \(Q\) by \(\mathbf t\)
changes its energy by \(-Q\mathbf F\cdot\mathbf t\). The total force is
\(Q\mathbf F\). Individual forces include both the explicit \(q_A\mathbf F\)
and the effects of the relaxed density. The field stays fixed when the
molecule rotates.
