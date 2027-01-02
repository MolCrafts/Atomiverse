## Molecular density and overlap

After `calc_energy(frame)` or `calc_forces(frame)`, read the density
\(P\) in electrons and the dimensionless overlap \(S\). For example,
count the valence electrons in the phosphine sulfide molecule above.

```python
density = method.last_density_matrix()
overlap = method.last_overlap_matrix()
print(np.trace(density @ overlap))  # 14 electrons
```

Each call returns an independent square NumPy array. Both axes follow
Frame atom order. Each hydrogen contributes one s orbital. B, C, N, O
and F contribute s, x, y, z. P, S and Cl append five normalized real d
orbitals in the order \(x^2-y^2, x^2+y^2-2z^2, xy, xz, yz\).
The polynomials give the signs in the laboratory axes.

The density sums both spins, including fractional occupations. With
explicit spin polarization each channel uses its own coefficients in
\(P = \sum_{\sigma} C_{\sigma}\,\mathrm{diag}(f_{\sigma}) C_{\sigma}^{T}\).
Both channels use the same overlap. For CPCM-X the orbitals are those
of the final gas calculation.

Both getters raise `RuntimeError` for a lattice, before convergence,
after a failed calculation or after changing the settings. Previously
returned arrays remain valid.
