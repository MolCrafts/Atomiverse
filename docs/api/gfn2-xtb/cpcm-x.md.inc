## Free energy in water

For an isolated neutral molecule or ion, use [CPCM-X](https://doi.org/10.1021/acs.jpca.3c04382)
to transfer the solute from a 1 mol/L ideal gas to a 1 mol/L solution at
298.15 K. Keep the electronic temperature at 0 K. CPCM-X requires
integer occupations and replaces any ALPB or GBSA model selected earlier.

```python
method = atv.semiempirical.GFN2(charge=0)
method.set_solvation(atv.semiempirical.CPCMX("water"))
result = method.calc_energy(frame)
print(result.energy_ha)  # solution energy in Hartree
print(method.last_gas_energy(), method.last_screened_energy())  # eV
print(method.last_solvation_energy())  # solution minus gas in eV
method.set_solvation(None)  # return to the gas phase
```

The first SCC calculation polarizes the solute inside a conductor.
The screened energy includes the cavity surface term. CPCM-X averages
the screening charges over surface segments and adds the restoring,
surface tension and standard state corrections. A second SCC calculation
gives the isolated gas energy and the Mulliken charges written to the Frame.
The iteration count includes both solves. Each has its own iteration limit.

The Frame receives the total solution energy. All `last_*` energies use
the Frame energy unit. Only water is tabulated. A request for another
solvent, a lattice, forces or stress raises an error. In a driver, register
a full neighbor list covering at least 12 Angstrom. The standalone call
registers it for you.
