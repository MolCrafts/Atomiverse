## Molecular gross-charge derivatives

After a cluster calculation, use `charge_derivatives()` to find how
each Mulliken charge changes when an atom moves. The result is in e/Å
even if the input Frame uses another length unit. A negative derivative
means the atom gains electrons as the coordinate increases.

Using the water molecule above, select the two hydrogen atoms in reverse order.

```python
response = method.charge_derivatives(atoms=[2, 1])
print(response.shape)  # (2, 3, 3)
print(response[0, 2, 0])  # dQ of O / dz of the second H [e/Å]
```

The axes are the displaced atom in selection order, the Cartesian
direction (x, y, z) and the charge atom in Frame order. Omit `atoms`
for all atoms in Frame order. Use distinct zero-based indices.
An empty list, duplicates or an index outside the molecule raise
`ValueError`. The query uses the saved geometry, so later edits to
the Frame have no effect. It leaves the accepted result unchanged.

Use a closed shell with a gap at 0 K and atomic SCC. The response
includes charge relaxation and the overlap derivative. It excludes
external point charges, solvation, range separation and orbital corrections.
A sampled external potential requires its gradient in eV/Å. For an isolated molecule,
summing over all charge atoms gives zero because the total charge is
fixed. Summing over all displaced atoms also gives zero because a rigid
translation preserves each charge.
