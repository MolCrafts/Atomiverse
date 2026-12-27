# Three-dimensional direct Ewald

## Reproduction

The external reference is single-rank LAMMPS 22 Jul 2025 Update 4
(`2025.7.22.4.0`), double precision, periodic LJ units. Run the first command
with its Python package, the second with Atomiverse and molpy, and the last
with both packages available. All commands start at the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/lammps_oracle/pin_ewald.py > regressions/longrange/ewald/lammps-20250722.jsonl
python regressions/longrange/ewald/replay.py
# Optional cross-check with a double-precision CUDA build
python regressions/longrange/ewald/replay.py --cuda
python benchmarks/compare/nacl-ewald-lammps/single_point.py
```

Each device starts from a fresh Frame. The JSON reports maximum relative
errors for energy, tag-ordered forces and the six corrected virials. The
optional CUDA comparison requires every component to agree with CPU within
1e−9 relative and with LAMMPS within 1e−8 relative, with no absolute floor.

The generator expands `tools/lammps_oracle/inputs/ewald/in.ewald`.
Each JSON line contains the cell (vectors in columns), Cartesian sites in
ID order, charges, split, table bits, index limit and actual mode count.
The LAMMPS API supplies extensive `pe`, `ecoul`, `elong`, volume, forces in
ascending ID order, and total, pair and reciprocal pressure tensors scaled
by volume divided by `nktv2p` (xx yy zz xy xz yz). For example the first
record has `vol=1728 pe=-0.3600464022970694 ecoul=0 elong=-0.3600464022970694`.

## Accuracy and pressure convention

For both the cube and the restricted triclinic cell, use charges summing to
0 or 0.375. At cutoff 2.5 and α = 0.68 no pair contributes. At cutoff 4 and
α = 0.52 only the pair separated by (3,1,1) contributes. Both cutoffs are
below half the smallest face spacing. Squared distance 11 is a table node
above the inner radius 1.5. The 12- and 16-bit tables give the same pair
energy −0.003330337877999367. Table 0 changes this by about −8.27e−10
because `PairCoulLong::compute` uses a polynomial approximation there.
Keep it as a diagnostic. Compare the two tables in pair energy and virial
to 1e−10 relative.

LAMMPS `src/KSPACE/ewald.cpp` (`setup`, `coeffs`, `coeffs_triclinic`)
uses explicit equal index bounds k, overriding the force estimate.
Use Atomiverse accuracy exp[−1.00001(πk/(12α))²] to include the boundary
of the sphere based on the shortest box edge. With k = 19 and 22 the cube
has 14,335 and 22,236 conjugate pairs, respectively, also checked in
`EwaldSum.RebuildKeepsPositiveHalfSphereOfCubicKVectors`. The tilted
LAMMPS spheres retain 17,678 and 27,373 modes. Require each program's
energy, every Cartesian force and each virial to change by less than
1e−10 relative on enlarging the sphere. Compare programs at both bounds
to 1e−8 relative per component with no absolute floor.

In LJ units the energy in `Ewald::compute` contains the uniform background
term \(E_b=-\pi Q^2/(2\alpha^2 V)\). Its reported virial sums only
the modes. Under affine strain at fixed α and fractional sites,
\(W_{ab}=-\partial E/\partial\epsilon_{ab}\) gives the additional
\(E_b\delta_{ab}\) because \(dV=V\,\mathrm{tr}(d\epsilon)\).
The replay prints both tensors and checks the corrected diagonal by
differentiating LAMMPS energy in the charged isolated cubic case with
a fourth-order centered stencil at ±0.00005 and ±0.0001. The three
derivatives minus the raw diagonals are −0.0002764527492,
−0.0002764527030 and −0.0002764527094. Omitting the term must fail.
Neutral records use the raw tensor directly.

## Bulk comparison

The separate single-point client perturbs a 36³ alternating salt lattice
at number density one by independent displacements of −1/8, 0 or 1/8
along each axis. Squared distances remain on the 16-bit table nodes.
Both methods use cutoff 9.5, skin 0.3, α = 0.32 and k = 22. The boundary
Gaussian is below 3e−16. Exclude input construction, then time the full
Evaluate.run and LAMMPS run 0 calls with forces and virial requested,
one warm-up each followed by five alternating pairs. There is no iteration
or convergence loop. Check energy and the final forces and virial outside
the timers. The real-space cutoff is shared, so the checks establish
agreement for this split, not convergence to an infinite real-space sum.

## Reciprocal modes on CUDA

For reciprocal vector G and cell column aᵢ, the integer index satisfies
|mᵢ| = |G·aᵢ|/(2π) ≤ Gcut |aᵢ|/(2π). Test the sphere inside those bounds
and keep the member of each ±G pair whose last nonzero index is positive.
Since S(−G) is the complex conjugate of S(G), doubling the Gaussian weight
accounts for both modes in energy, forces, virial and curvature. Self and
background terms occur once even if the sphere contains no nonzero mode.

For N atoms and M retained modes, a block reduces the complex structure
factor for each mode. Blocks over atoms and disjoint mode subsets deposit
partial forces through the atomic force codec. This costs O(NM) work and
O(M) reciprocal storage without materializing the atom-by-mode matrix.
