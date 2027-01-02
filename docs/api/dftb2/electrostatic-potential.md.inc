## Molecular electrostatic potential

After `calc_energy(frame)` or `calc_forces(frame)` converges with
`boundary=DftbBoundary.cluster`, sample the potential without repeating SCC.
For the water molecule above, the first point is on the hydrogen side.

```python
points = [[0.2, -0.4, 2.0], [-1.0, 0.3, -1.5]]  # Cartesian coordinates [Å]
potential = method.electrostatic_potential(points)  # Hartree/e
```

The sign follows the energy of a probe electron, as in the DFTB+ 26.1
`dftbp_get_elstat_potential` query. A positive source gives a negative
value. Negate the result for the potential felt by a positive test charge.
The zero is at infinity. With the net Mulliken charges \(q_A\) in e and
distances \(r_A\) in Bohr, the result in Hartree/e is

\[
  V = -\sum_A \frac{q_A}{\sqrt{r_A^2 + \epsilon^2}},
  \qquad \epsilon = 10^{-6}\ \mathrm{Bohr}.
\]

Only the molecular charges contribute. An applied field can change these
charges during SCC but its own potential is excluded. The input always
uses Å, even for other Frame unit styles. Supply one or more finite triples
away from nuclei, in the continuous coordinates of the molecule including
image flags. The returned array has one value per point in input order.

The method keeps the accepted geometry and charges. Editing the Frame
afterwards does not change the result. The query leaves the energy,
charges and Frame untouched. A failed calculation or a change that clears
the SCC results requires a new calculation before sampling.
