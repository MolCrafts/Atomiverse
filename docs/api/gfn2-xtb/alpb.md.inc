## Molecular ALPB solvation

Use the isolated molecule above. The solvent reaction field acts on the
Mulliken charges during each SCC iteration. The fitted solvent contribution
includes the polar response, cavity surface energy, hydrogen bonding and a
constant shift (Ehlert et al., *J. Chem. Theory Comput.* **17**, 4250, 2021).
The standard state is 1 mol/L in both gas and solution.

```python
method.set_solvation(atv.semiempirical.ALPB("water"))
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_solvation_energy())
method.set_solvation(atv.semiempirical.ALPB("acetone"))
method.calc_forces(frame)
method.set_solvation(None)
method.calc_forces(frame)
```

Both energies use Frame units (eV here). The total includes the solvent
contribution evaluated at the solution density. Subtracting a separate
vacuum total also includes the cost of changing the density. Replacing
the solvent clears the previous results. In vacuum the solvent contribution
is zero after a successful call.

Standalone calls register a full neighbor list spanning the molecule.
For a driver, set the solvent before building and provide a full list
covering every pair throughout the run. Lattice boundaries are unsupported.
