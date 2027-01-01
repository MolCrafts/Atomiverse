## Molecular LC-DFTB

Long-range exchange changes the orbital gap of conjugated molecules. Use
the OB2 1-1 base parameters for a closed-shell H/C/N/O molecule at 0 K.
For example, with the molecular Frame above in electronic units,

```python
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_range_separation(omega=0.3)  # inverse Bohr
method.set_convergence(1e-10)  # electrons
method.set_max_iter(250)
forces = method.calc_forces(frame)  # (atoms, 3), eV/Angstrom
print(method.last_energy(), method.last_e_exchange(), method.last_homo_lumo_gap())  # eV
print(method.last_charges())  # e
```

The setter replaces the local parameters with the full OB2 base set,
including the repulsive splines. Only 0.3 per Bohr matches these tables.
`sk_set` records the constructor choice. `range_separation` gives the
active screening parameter. Pass `None` to restore mio. The gap is
`None` if there is no occupied or no empty orbital.

The long-range interaction is \((1-\exp(-\omega r))/r\). The SCC loop
mixes the change in density from the neutral free atoms. It tests both
the density and the Mulliken charges for convergence. The total includes
half the trace of this density change times the exchange Hamiltonian.
A mounted calculation needs a full neighbor list spanning the molecule,
including distant fragments.

`calc_forces` writes energy, charges and forces to the Frame. It returns
the signed forces in the Frame's units. The analytic gradient uses the
converged density and energy-weighted density. It includes the change
in orbital overlap and the radial derivative of the screened interaction.
The latter extends beyond the range of the orbital tables.

This option excludes stress, spin, on-site corrections, charge prediction,
shell-resolved SCC, uniform fields, GBSA, D4, periodic D3 and TD response.

The [OB2 tables](https://github.com/dftbparams/ob2) by Marcus Elstner,
Karlsruhe Institute of Technology (2017), were converted to static sp
grids and splines under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Publications using these parameters must cite
[J. Chem. Theory Comput. **14** (2018)](https://doi.org/10.1021/acs.jctc.7b00947).
For the method see Lutsker, Aradi and Niehaus, J. Chem. Phys. **143**,
184107 (2015).
