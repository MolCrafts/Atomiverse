## Molecular GBSA

Use a cluster for a molecule in a dielectric continuum. Supply a radius
in Å for each atomic number, a dimensionless dielectric constant and a
surface tension in eV/Å². The example values illustrate a water-like
solvent. They are not a fitted set of hydration free energies.

```python
import atomiverse as atv

se = atv.semiempirical
method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
method.set_convergence(1e-10)
radii = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52}
method.set_solvation(se.GBSA(78.4, radii, surface_tension=0.002, probe_radius=1.4))
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_e_gb(), method.last_e_surface())
method.set_solvation(None)
```

The energy outputs use the Frame energy unit. The total includes the
electrostatic reaction energy and the surface term. To obtain a change
relative to vacuum, call `calc_energy(frame)` after removing the solvent.
Charges relax in solution, so the total change can differ from the sum
of the two terms.

For mio and 3ob, the Still kernel uses OBC-II Born radii \(B_i\) with
unit descreening, unit scale and zero offset. For a sphere of radius
\(a\) fully inside a neighbour of radius \(b\) at distance \(r\),
DFTB+ 26.1 GeneralisedBorn extends the spherical cap integral from
\(a\) to \(r+b\). Molecular GBSA uses this same lower limit for the
Born radii and their derivatives. It adds no separate full shell between
\(a\) and \(b-r\).

The solute permittivity is one. In atomic units,

\[
G_{ij} = \frac{1/\epsilon-1}
 {\sqrt{r_{ij}^2 + B_i B_j \exp[-r_{ij}^2/(4B_i B_j)]}},\qquad
E_{\rm GB}=\tfrac12 \Delta q^\mathsf{T}G\Delta q .
\]

The SCC Hamiltonian and its overlap derivative use the same reaction
potential \(G\Delta q\). With shell SCC, the solvent sees the sum of the
shell charge fluctuations on each atom. The forces include derivatives
of both the Born radii and the exposed area. The molecular virial needs
a box of positive volume. A driver needs a full neighbor list covering the
whole molecule. The standalone call registers that list itself. Remove
GBSA before using `u_eff` or computing excitations.

The default surface is the exact exposed area of the union of spheres
with radii enlarged by the probe radius (default 1.4 Å). Its derivative
can jump at tangency. For smooth forces, set `smoothing=0.3` (half-width
in Å). This selects the cubic exposure function of Im, Lee and Brooks
(2003), integrated on a 302-point Lebedev grid per atom. The finite grid
introduces a small orientation dependence. The isolated sphere of
inflated radius \(R\) has area \(4\pi(R^2+w^2/5)\) at half-width \(w\).
To match the numerical surface convention of DFTB+ 26.1, use the same
radii, grid and smoothing with zero area tolerance. Its numeric surface
coefficient multiplies \(10^{-5}\) Hartree/Bohr², so convert the
coefficient to eV/Å² before passing it here.
