## Electronic temperature

Use Fermi–Dirac occupations for molecules with shared or spin-polarized
orbitals and for neutral singlet cells with shared orbitals (`spin_scale=0`).
Set the temperature in kelvin. The default is 0 K. Cells use Fermi filling
at any positive temperature. Molecules retain integer occupations through
0.1 K. The molecular charge fixes the electron count. The multiplicity
fixes the difference between the alpha and beta counts.

```python
warm = atv.semiempirical.GFN2(electronic_temperature=300)
forces = warm.calc_forces(frame)
print(warm.last_occupations(), warm.last_electron_count())  # e
print(warm.last_entropy())  # in units of the Boltzmann constant
print(warm.last_energy(), warm.last_internal_energy())  # eV for this Frame
```

The energy on the Frame and in `last_energy()` is the Helmholtz free
energy \(A=U-TS\). Both energies use the Frame's units. The density that
determines the charges, multipoles and D4 interaction includes the thermal
occupations. The forces are the negative gradient of \(A\) at fixed temperature.
The change of occupations cancels the entropy derivative, so the same
occupations weight the orbital energies in the overlap force.

For the [methyl radical](#open-shell-molecules), use the methyl Frame
from that example. Set `spin_scale=1.0` to relax the two spin channels
separately at the chosen temperature.

```python
radical = atv.semiempirical.GFN2(multiplicity=2, electronic_temperature=10000, spin_scale=1.0)
forces = radical.calc_forces(frame)
alpha = radical.last_alpha_occupations()  # e per orbital
beta = radical.last_beta_occupations()  # e per orbital
print(alpha.sum(), beta.sum())  # 4 e and 3 e
```

Each spin has its own orbital energies and chemical potential. Setting
`spin_scale=0` restores shared orbital energies and retains separate
chemical potentials. For \(N\) valence electrons and multiplicity \(M\), each SCC
step fills \((N+M-1)/2\) alpha and \((N-M+1)/2\) beta electrons. Heating
redistributes each population among the orbitals while preserving both
counts. The sum by level index is `last_occupations()`. Entropy uses
the individual probabilities for each spin.
