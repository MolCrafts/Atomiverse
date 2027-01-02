## Self-consistent orbital +U

For a restricted mio molecule of H, C, N or O, select one orbital
block per element.
This example applies a fully localized limit (FLL) correction to the p
orbitals of every nitrogen atom. The key is the atomic number and the
value gives the block and the effective interaction \(U-J\) in eV.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, electronic_temperature=3000)
method.set_hubbard_correction({7: ("p", 2.0)})
forces = method.calc_forces(frame)  # eV/Å in metal units
populations = method.last_shell_populations()  # electrons, s then p on each atom
correction = method.last_e_u()  # already included in last_energy()
```

At positive electronic temperature (K), the Fermi occupations enter the
local population matrix on every SCC step. `last_occupations()` gives the
electrons per orbital, counting both spins. `last_entropy()` gives \(S/k_B\).
`last_energy()` and the forces use the Mermin free energy \(E-TS\) at
fixed electron count. Use `last_internal_energy()` for \(E\). Omit
`electronic_temperature` for the default of 0 K.

Choose `"sp"` to include the s orbital and its coherences with p in one
block, or `"s"` for the s orbital alone. H has only s. An omitted element
or a zero interaction contributes no correction. Pass `{}` to turn off
the orbital calculation and clear the stored results.

The local block \(Q\) of \((PS+SP)/2\) counts both spins. Each spin has
occupation \(Q/2\), giving a correction of
\((U-J)\operatorname{Tr}(Q-Q^2/2)/2\). Its derivative enters the Hamiltonian
at every SCC iteration and the overlap contribution to forces and stress.
The SCC tolerance applies to atomic populations and to matrix entries
in blocks with nonzero interaction. Rotations among degenerate orbitals
in an inactive shell leave its population unchanged.
`set_shell_resolved_scc(True)` also resolves the Coulomb interaction by
shell and checks each shell population for convergence.
A direct call builds the full molecular neighbor list. In a driver,
provide a full list covering the molecule. FLL excludes LC-DFTB, on-site integrals,
the equal-filling correction in `set_spin` and TD response.
