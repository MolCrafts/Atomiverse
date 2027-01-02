### Neighbor lists on a driver

`calc_energy`, `calc_forces` and `atv.single_point` build a full neighbor
list for the given molecule. On a driver, register a list explicitly.
For the H₃PS frame above, use a 4 Å cutoff and a 0.3 Å skin.

```python
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
driver.set_evaluator(atv.semiempirical.GFN2())
driver.run(frame)
print(frame.meta["energy"])
```

For a molecule, GFN2 counts each pair of distinct atoms once, even if
several periodic copies appear in the list. Coordination, repulsion,
Coulomb and multipole interactions, orbital integrals, D4 dispersion and
their force contributions use the same pairs. GFN2 refreshes the pairs
on every evaluation, including after atoms move or change order.
The lattice boundary retains separate periodic images.

The molecular coordination function has a positive tail at every distance.
Use one rank and choose a cutoff in the driver's length unit that covers
the largest distance between atoms in the **unwrapped** molecule. Allow for
stretching and for all displacements in a finite-difference Hessian.
GFN2 checks the unwrapped distances before each SCC calculation. It raises
an error if a pair is missing from the list or exceeds the cutoff, even if
a closer periodic copy is listed. Repeating `Evaluate.run` on the same
geometry preserves this check across periodic faces. GFN2 uses the
difference between the atoms' image flags, so moving both atoms by the
same number of cells leaves the check unchanged. The molecular integrals
use positions relative to the first atom. A common image shift therefore
preserves the energy and forces in zero field. In a [static electric
field](#static-electric-field), a charged molecule retains the energy
contribution from its position relative to the input origin.

When the input and driver use different length units, GFN2 compares
the unwrapped distance and cutoff in Å. For example, a listed 1 Å bond
fits a 0.1 nm cutoff. Both a 1.25 Å bond along one axis and a bond with
components (0.75, 1, 0) Å fit a 0.125 nm cutoff. A smaller cutoff rejects
both. In the other direction, a 0.125 nm bond fits a 1.25 Å cutoff.
The single point leaves the input coordinates unchanged.

GFN2 clears its previous results when it starts an evaluation. If the
driver fails during setup, for example because no neighbor list was
registered, GFN2 may still report the previous energy and charges.

The list includes pairs strictly inside the cutoff plus the skin. GFN2
accepts a listed pair exactly at the cutoff. Use a positive skin at equality.
With zero skin, leave a margin for rounding when positions wrap across a
cell face. For example, for a 1 Å H₂ bond use a 1.01 Å cutoff with zero
skin or a 1 Å cutoff with a 0.3 Å skin.

In C++, `cpu::single_point(frame, gfn2)` supplies the list and writes energy,
charges and forces in the Frame's units. This also works when you pass
the method through a `cpu::Component&` reference. Include
`atomiverse/cpu/evaluate/single_point.h` for this helper.
For an explicit `cpu::Evaluate` driver, set `eval.set_units("metal")` for Å and eV.
Register `cpu::NeighborList<>{4.0, 0.3}` with `eval.set_neighbor` and
`cpu::semiempirical::GFN2{charge, multiplicity}` on `evaluate::Phase::evaluate`.
For the corresponding Hessian, use the same list settings on the Hessian driver.

```python
hessian = atv.vibration.Hessian()
hessian.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
hessian.set_evaluator(atv.semiempirical.GFN2())
print(hessian.run(frame).hessian.shape)
```

For an extended molecule, scale the cutoff with its size.
Raise the iteration limit if needed, for example
`method.set_max_iter(250)` for the Gly53 aldehyde.
The energy includes charge-dependent D4 pairs out to 50 Bohr and neutral
three-body dispersion with each edge limited to 25 Bohr. Contributions
decrease smoothly to zero over the last 0.05 Bohr of each range.
This affects both the total energy and the forces on long chains.

Gly24 and Gly53 aldehyde energies, Mulliken charges and all signed force
components were compared with xtb 6.8.0, including the two water components affected
by the 6.7.1 orientation error. The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn2-xtb/REFERENCE.md)
explains how the reference was checked.
