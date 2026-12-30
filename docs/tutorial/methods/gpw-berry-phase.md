# GPW Berry-phase polarization

Use `atv.gpw.BerryPolarization` to compare two geometries of a neutral periodic
insulator in the same orthorhombic cell. Build the method on the first Frame.
For each direction the calculation samples `k_perp**2` strings with
`k_string` points each, starting at longitudinal coordinate zero. The last
link crosses the Brillouin-zone boundary with the same positive step as the
others.

## Python example

```python
import math

import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å


def water(dz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(8 * bohr)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    xyz = np.array([[5, 5, 5], [6.7, 5, 5.6 + dz], [4.2, 6.5, 5.6]])
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values * bohr)
    frame["atoms"] = atoms
    return frame


kinds = [
    atv.gpw.Kind(8, "SZV-GTH-PADE", "GTH-PBE-q6"),
    atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1"),
]
method = atv.gpw.GpwDft(kinds, 240, "PBE")
method.set_grid(1, 40)
method.set_eps_default(1e-12)
method.set_convergence(1e-10, residual=1e-10)
method.set_max_iter(200)
initial = water(0)
method.build(initial)
berry = atv.gpw.BerryPolarization()
berry.set_strings(1, 2)
berry.set_directions([False, False, True])
a = berry.compute(method, initial)
b = berry.compute(method, water(0.04))
delta = math.remainder(b.p_frac[2] - a.p_frac[2], a.quantum)
print(delta, "e along z")
```

The Python Frame stays unchanged. Both results own their data. The method keeps
`k_points` and `last_result` for the last selected axis in x, y, z order.
`energy_ha` is the energy of that mesh. Different meshes converge independently.
When the two counts coincide the weighted point sets are identical, so one
SCF suffices. A cyclic permutation of the three integer grid indices addresses
the orbitals in the final mesh order.

## Reading the result

For each spin the phase is the argument of the product of occupied overlap
determinants along a string, averaged over transverse strings after unwrapping
about their circular mean. Each AO overlap contains \(e^{-i\mathbf b\cdot\mathbf r}\)
with the unwrapped reciprocal step \(\mathbf b\). The signs therefore give

\[
 p_i^\mathrm{el} = (\varphi_{\alpha i}+\varphi_{\beta i})/(2\pi),\qquad
 p_i^\mathrm{ion} = \sum_a Z_a^\mathrm{val}\,\mathrm{frac}(R_{ai}/L_i).
\]

- `phase_alpha` and `phase_beta` are in radians. An empty spin contributes
  zero. Closed shells repeat the same phase. `phase_el` is their mean.
- `p_frac` is the sum of `p_el_frac` and `p_ion_frac` wrapped into
  \((-Q/2,Q/2]\). The `quantum` \(Q\) is 2 e for a restricted calculation
  with exclusively even valences and 1 e otherwise. On a computed axis
  \((p_i^\mathrm{ion}+p_i^\mathrm{el}-p_i)/Q\) is the integer branch.
- `dipole_e_ang[i]` equals \(L_i p_i\) in e Å. Divide by the cell volume in
  Å³ for polarization in e/Å². Consult `computed` first. Unselected axes
  have zero phase, electronic and total terms and dipole. The ionic term
  is available on every axis.

Use small displacement steps to follow a continuous branch. For a signed
reference change \(\Delta p_\mathrm{ref}\), compare
\(|\mathrm{remainder}(\Delta p-\Delta p_\mathrm{ref},Q)|/Q\).
The two-electron quantum distinguishes branches separated by one electron.

Use fixed occupations, with `method.set_spin(n_alpha, n_beta)` before
building for collinear spin. The counts must sum to the valence charge.
Every sampled spin and k point needs an empty band. The lowest empty level
must exceed the highest occupied level across each mesh and both spins by
more than twice the SCF residual tolerance in Hartree. This sampled gap
cannot certify unsampled points. Nonconvergence, vanishing links, smearing,
isolated cells and frozen GAPW inputs are rejected.

## Reference calculations {#periodic-berry-gpw-uks}

The water example gives a signed change of about \(+0.00182\) e. For a
single string of \(J\) points, a supercell of \(J\) exact repeats along the
string samples the same sectors at Γ if the density respects translations
and the real-space grids are commensurate. Divide the longitudinal dipole by
the supercell length once. The CP2K 2026.2 periodic moments of the two water
supercells give \((3.009200-2.935192)/40.66793966\) in units of \(e\).

For an independent check of each spin, project
\(\exp(-2\pi i r_i/(J L_i))\) into the occupied supercell orbitals sampled
on the real-space grid. This operator moves each k sector to its neighbour.
The determinant of the cyclic permutation contributes
\((-1)^{(J-1)n_\mathrm{occ}}\) per spin. Remove this factor before comparing
phases. The orbital check retains the two-electron branch even when a
printed dipole resolves only one electron.

The [historical silicon calculation](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/berry-phase)
used a four-atom tetragonal cell and one four-point string. Its CP2K 2026.1
timing used Γ periodic moments in the primitive cell. The two runs sampled
different k points, so those times cannot establish a speed comparison for
finite strings.

## References

- [King-Smith and Vanderbilt, *Phys. Rev. B* **47**, 1651 (1993)](https://doi.org/10.1103/PhysRevB.47.1651)
- Spaldin, *J. Solid State Chem.* **195**, 2 (2012)
