# Squared cosine angles

Run from the repository root with one rank and LAMMPS 22 July 2025 (MOLECULE).

```sh
python tools/lammps_oracle/pin_angle_cosine_squared.py > regressions/forcefield/angle-cosine-squared/lammps-20250722.jsonl
python regressions/forcefield/angle-cosine-squared/proof.py
```

The pin script supplies the coordinates and coefficients to
`tools/lammps_oracle/inputs/charmm_public_proof/in.single` and expands the
topology capacity for the two-type chain. Consecutive triples use successive
coefficient rows (K in eV, equilibrium angle in degrees). Pair forces vanish.
LAMMPS `AngleCosineSquared::compute` and `Angle::ev_tally` at
`c7ae612a9497437412cb787b78769570f48653dd` give the energy (eV), forces in
tag order (eV/Å) and configurational virial (xx yy zz xy xz yz, eV) from
pressure times volume divided by nktv2p.

For both public drivers require finite results and relative error at most
1e-8 on each nonzero component. For exact reference zeros use 1e-12 absolute.
Parallel and antiparallel arms have zero cosine gradient, the equilibrium
parallel pair also has zero energy, and planar triples have no out-of-plane
forces or virial. An axis-aligned arm has no longitudinal force.
