## Equal-filling +U stress

For the same periodic water frame, use mio at 0 K. The array index
is the atomic number. A zero value turns off the correction for that element.

```python
d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
d.set_convergence(1e-11)  # e
d.set_k_points(se.MonkhorstPack((3, 1, 1)))  # omit for Gamma
u = [0.0] * 96
u[1], u[8] = 1.0, 4.0  # eV for H and O
d.set_spin(u_eff=u)
stress = d.calc_stress(frame)  # eV/Å³, xx, yy, zz, xy, xz, yz
```

The energy adds \(E_U=\sum_A U_A n_A(1-n_A/N_A)/2\) after SCC, where
\(n_A\) is the valence count minus the reported charge and \(N_A\) is twice
the number of atomic orbitals. Strain changes these populations. To include
that response, hold \(v_A=U_A(1/2-n_A/N_A)\) fixed and add
\(\lambda\sum_A v_A n_A\) to the SCC functional. Its derivative with respect
to \(\lambda\) at stationarity is \(\sum_A v_A n_A\). Differentiating the
stress with respect to \(\lambda\) therefore gives the +U stress correction.
Two opposite shifts of at most 1 meV give the central difference. The
reported charges and energy belong to the unshifted system.

On a mesh, sum the Mulliken populations with their k-point weights before
evaluating \(E_U\) and \(v_A\). Both field calculations use the same mesh.
Strain holds the fractional atomic and k-point coordinates fixed, so the
Bloch phase for each image stays constant. Folding time-reversed pairs
preserves the tensor. Compression is positive. The Frame stores the
virial, equal to the returned stress times the cell volume.
