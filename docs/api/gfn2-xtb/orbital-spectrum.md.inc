## Orbital spectrum

Return to the phosphine sulfide Frame from the first example. Read the
levels and occupations from the same converged calculation.

```python
method = atv.semiempirical.GFN2(electronic_temperature=300)
method.calc_energy(frame)
levels = method.last_orbital_energies()  # eV
occupations = method.last_occupations()  # electrons per level
print(method.last_homo_lumo_gap())  # eV
```

The arrays are independent copies in ascending energy order, including
repeated and unoccupied levels. Levels and gaps stay in eV for every Frame
unit style. The gap is the spacing across the integer alpha electron count
before thermal smearing. For separate spin channels, the levels and gap
refer to alpha, while occupations sum both channels by level index.

Before a successful calculation, after a failed solve or after changing
settings, the arrays are empty and the gap is NaN. The gap is also NaN if
there is no occupied level or no higher level.
