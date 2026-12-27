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

Run `python regressions/forcefield/angle-cosine-squared/proof.py --device both`
with an FP64 CUDA build to compare both drivers against the pins and CUDA
against CPU (1e-9 relative, 1e-12 absolute for exact zeros). The equilibrium
case requires exact zeros throughout. Doubling K on the acute case and
swapping the chain types must each fail comparison.
CUDA MD requests virial tallying through a pressure series sent to the null device.

The device specializes the harmonic angle kernel for one thread per triple.
For independently imaged legs u and v, let c be their clamped cosine,
d = c − cos θ₀ and r = |u||v|. Differentiating Kd² gives the first force
2Kd(cu/|u|² − v/r). Exchange u and v for the other endpoint and balance
both at the center. This takes linear work without a sine denominator.
The kernel reuses the fixed-point deposits and block virial reductions.

For periodic liquid trimers, run `benchmarks/compare/angle-charmm/bulk.py`
with `--style cosine/squared --atoms 50001` in a scratch directory. Use
`prepare`, then `check-lammps`, `check-cpu`, `check-cuda` and the matching
`lammps`, `cpu`, `cuda` modes from that directory.

In the crossing case, the first atom's y projections cancel to
−6.938893903907228e−18 eV/Å in the pin. Its relative bound still applies.
The [FP64 force representation](../small-force-resolution/REFERENCE.md#force-calculation-and-representation)
uses 45 fractional bits to resolve this residual. This leaves 18 magnitude
bits for accumulating whole ticks in the signed residual word. The coarse
force range and overflow checks are unchanged.
