## Molecular D4 dispersion

For an isolated molecule, pass `DftbD4` to `set_dispersion`. This replaces
D3, including any periodic sum. Using the water frame above in electronic
units, run

```python
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_dispersion(se.DftbD4(three_body=True))
forces = method.calc_forces(frame)  # eV/Å
print(method.last_e_disp())  # eV
method.set_dispersion(None)  # remove dispersion
```

The [D4 model](https://doi.org/10.1063/1.5090222) fits EEQ charges to
the geometry and constrains their sum to the molecular charge in e.
The forces include the response of these charges. The SCC Mulliken
charges stay unchanged. The molecular stress includes the force virial
divided by the box volume.

By default only BJ pairs contribute. With `three_body=True`, neutral
ATM triples also contribute. The [published fits](https://doi.org/10.1063/1.5143190)
differ between these choices and between mio and 3ob. Read the resolved
coefficients on `method.dispersion`. To override them, pass `s6`, `s8`,
`a1` (dimensionless) and `a2` (Bohr) to `DftbD4`. To isolate the ATM term
by subtraction, use identical coefficients for both calculations.

D4 coordination, pairs and triples use cutoffs of 30, 60 and 40 Bohr,
respectively. EEQ needs the whole molecule. Standalone calls build the
list automatically. In a driver, register a full neighbor list spanning
all owned atoms on one process.
