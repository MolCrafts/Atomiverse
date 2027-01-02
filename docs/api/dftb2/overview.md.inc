Self-consistent-charge **DFTB2** (Elstner et al., *Phys. Rev. B* **58**, 7260
(1998)): minimal valence LCAO with two-centre Slater–Koster hoppings and
overlaps, second-order charge self-consistency on Mulliken fluctuations
\(\Delta q_A\) through the Elstner \(\gamma_{AB}\) kernel, and a short-range
pair repulsive; optionally collinear spin polarization (Köhler / DFTB+ spin
channel), D3(BJ) or D4(BJ) dispersion, DFTB+U, Γ-point or Monkhorst–Pack periodic
sums, analytic nuclear forces and analytic cell stress. The concrete method
is `cpu::semiempirical::DFTB2`. Its constructor fixes the physical system: SK
set, boundary, charge, multiplicity and electronic temperature. The setters
`set_convergence`, `set_max_iter`, `set_mixing`, `set_spin` (spin constants and
equal-filling +U), `set_hubbard_correction`, `set_shell_resolved_scc`,
`set_k_points`, `set_dispersion`, `set_solvation`, `set_range_separation`,
`set_electric_field`, `set_external_potential`, `set_point_charges`, `set_ewald` and `set_predictor`
tune the calculation. A cluster can use a uniform field, a
[sampled potential](#sampled-electron-potential) and [point charges](#molecular-point-charges) together.
`calc_energy(frame)` overwrites energy [eV] and charges [e] and preserves
forces. `calc_forces(frame)` also overwrites forces [eV/Å]. In electronic
units, `calc_stress(frame)` returns intensive stress [eV/Å³] and writes
the extensive virial on `kStress` [eV, Voigt `(xx,yy,zz,xy,xz,yz)`]. Other
unit styles use their own pressure and energy units, and the `last_*()`
results follow the same units. When mounted in Evaluate, the method accumulates the requested energy, force and
supported stress contributions. Mulliken data are also read back
through `last_charges()` / `last_mulliken_spin()`. Linear-response
excitations on the same object are on [TD-DFTB](semiempirical-td-dftb.md#td-dftb-h2);
the third-order extension is [DFTB3](semiempirical-dftb3.md#dftb3-water-mio).

For `boundary=cluster`, register a full neighbor list in `Evaluate` or MD.
Choose a cutoff larger than the greatest distance between atoms during
the run. The charge interaction continues beyond the Slater–Koster
tables. A missing list or a missing partner raises an error.
Keep all atoms on one rank. Each periodic copy counts as the same
partner, and distances use the unwrapped positions. Direct
`calc_energy`, `calc_forces` and `calc_stress` calls build their own list.

For example, for a molecule spanning less than 5 Å in a metal-style Frame,

```python
se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(5.0, 0.1))  # cutoff and skin in Å
driver.set_evaluator(method).run(frame)
```

The [reference record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2)
holds the inputs and outputs behind the numbers on this page. It also compares
H₂O on mio-1-1 with DFTB+ 24.1 (−110.9589675208 eV, tol 1e-4 eV), an eight-water
7.0 Å cell with DFTB+ (Ewald \(\gamma\), SCC energy and forces), the D3(BJ)
cluster and lattice sums with s-dftd3 1.2.1, and the analytic stress of H₂O, O₂
and NO with strain differences. There, charge extrapolation (`set_predictor`)
leaves the energy unchanged and needs at least 1.25 times fewer SCC iterations.
