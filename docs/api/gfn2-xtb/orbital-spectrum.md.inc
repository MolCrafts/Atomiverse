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

For the methyl radical in the [open-shell example](#open-shell-molecules), read each spin channel
separately. The four alpha electrons and three beta electrons fill levels
in ascending order within their own channel.

```python
method = atv.semiempirical.GFN2(multiplicity=2, spin_scale=1)
method.calc_energy(frame)  # methyl radical
alpha = method.last_alpha_orbital_energies()  # eV
beta = method.last_beta_orbital_energies()  # eV
print(alpha, method.last_alpha_occupations())
print(beta, method.last_beta_occupations())
print(method.last_alpha_homo_lumo_gap())  # alpha[4] - alpha[3], eV
print(method.last_beta_homo_lumo_gap())  # beta[3] - beta[2], eV
```

With `spin_scale=0`, both channels share the same levels. Their gaps can
still differ because each uses its own integer electron count before
smearing. A channel with no electrons or no higher level has a NaN gap
and still reports all its levels. Before a successful calculation, after
a failed solve or after changing settings, the arrays are empty and the
gaps are NaN.
