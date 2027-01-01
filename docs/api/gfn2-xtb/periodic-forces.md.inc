## Periodic energies and forces

Set `boundary=atv.semiempirical.DftbBoundary.lattice` to sum over periodic
images at Γ. The cell vectors are the **columns** of the cell matrix.
For a neutral singlet with three periodic axes, use the same Frame for
energy, Mulliken charges and signed nuclear forces.

```python
import atomiverse as atv

lattice = atv.semiempirical.DftbBoundary.lattice
method = atv.semiempirical.GFN2(boundary=lattice)
method.set_convergence(1e-9)
method.set_max_iter(250)
forces = method.calc_forces(frame)  # (atoms, 3), eV/Å in electronic units
print(frame.meta["energy"])  # eV per cell
print(frame["atoms"]["charge"])  # e per atom
```

For energy and charges alone use `method.calc_energy(frame)`. The example
below shows how to construct a periodic Frame. Translating an atom by
whole lattice vectors preserves its results. Doubling the cell changes the
states sampled at Γ, so compare each supercell with its own calculation.

The finite charge sum starts from the primary cell on all three axes for
crystals, including layers and chains. A rigid translation that moves atoms
across a face can change the residual of the truncated sum. Use the same
origin when comparing crystal energies. If all sites fit within less than
half a period in each of the three directions, the solver keeps the
cluster together even when it crosses a face.
