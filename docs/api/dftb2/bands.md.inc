To plot bands, first converge the density on the integration mesh.
Pass the points to `bands` as triples of fractional reciprocal coordinates.
For example, sample the line from Γ to the midpoint of the first
reciprocal lattice vector.

```python
d.calc_energy(frame)
path = [(k, 0.0, 0.0) for k in np.linspace(0.0, 0.5, 40)]
levels = d.bands(path)  # eV for this electronic Frame
```

Each row gives the eigenvalues in ascending order at one point.
Repeated points and degenerate bands are retained. Open shells have all
alpha bands followed by all beta bands. The energy zero is that of the
Slater-Koster Hamiltonian, with no subtraction of the Fermi energy.
The calculation holds the converged atomic charge and spin potentials
fixed. It leaves the mesh, charges and occupations unchanged. D3 and the
post-SCC equal-filling correction contribute only to total energies.
The method keeps the geometry from the last standalone periodic evaluation.
Run `calc_energy` again after changing the geometry, mesh, Ewald settings
or spin parameters. The result uses the energy unit of that Frame.
