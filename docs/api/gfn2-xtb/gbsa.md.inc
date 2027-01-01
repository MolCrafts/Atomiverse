## GBSA in solution

For the molecule above, compare the solution and vacuum energies at the
same geometry. Select the model before building a driver.

```python
method.set_solvation(None)
method.calc_energy(frame)
vacuum = method.last_energy()
method.set_solvation(atv.semiempirical.GBSA("water"))
forces = method.calc_forces(frame)
print(method.last_energy() - vacuum, method.last_solvation_energy())  # eV
method.set_solvation(None)
```

The first value includes relaxation of the electron density. The second is
the solvent term at the converged solution density. Both refer to equal
volumes of gas and solution (1 mol/L in each phase). The fitted constant
is included once per molecule. No pressure correction is added.

GBSA couples Mulliken charges to the Still reaction field and the
charge-dependent hydrogen bond term at each SCC step. The surface term uses
a 230-point angular grid per atom. Forces include the response of the
surface and the Born radii to nuclear motion. Standalone calls register a
full neighbor list automatically. In a driver, supply a full list spanning
the molecule throughout its motion.

Use a fitted name in lowercase. The choices are `acetone`, `acetonitrile`,
`benzene`, `ch2cl2`, `chcl3`, `cs2`, `dmf`, `dmso`, `ether`, `hexane`,
`methanol`, `thf`, `toluene` and `water`. An unknown name raises
`ValueError`. Use `set_solvation(None)` to restore vacuum.
