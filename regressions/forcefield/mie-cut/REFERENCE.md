# Normalized cutoff Mie pairs

The external reference is LAMMPS 22 Jul 2025 Update 4 (Python package
2025.7.22.4.0, library version 20250722), single rank with EXTRA-PAIR.
From the repository root, with each program's Python environment active for
its command, run

```sh
python tools/lammps_oracle/pin_mie_cut.py > regressions/forcefield/mie-cut/lammps.jsonl
OMP_NUM_THREADS=1 python benchmarks/compare/mie-cut/replay.py
```

The templates under `tools/lammps_oracle/inputs/` are `radial/in.dimer`,
`mie-cut/in.mixed` and `mie-cut/in.special`. Each line of
[lammps.jsonl](lammps.jsonl) gives the complete variable inputs and the
printed `values` in LJ units. Atoms are [zero-based type, x, y, z] in tag
order in a periodic cube of side 12 with unit masses. Typed coefficient rows
start with two zero-based types. The pin adds one to each type for LAMMPS.
All cases use `tail no`, `thermo_modify norm no` and `run 0`. The output is
total potential energy, xyz forces by tag, then the six virials xx, yy, zz,
xy, xz, yz from `compute pv all pressure NULL virial` times volume divided by
`nktv2p`. For example, the fractional dimer prints energy
−0.16245889295030436 and first force component −22.68714986013284.

Compare every component of both Python MD at step zero and Evaluate with
relative tolerance 1e-8 for nonzero references and absolute tolerance 1e-12
for zeros. Require exact zeros for cut, outside and cross-cut. The image
case crosses the periodic boundary. The close and near-minimum cases probe
cancellation. The cluster exercises both orientations of an override.

The four-site chain uses zero-based `bonds` rows, converted to one-based
tags for LAMMPS. The first bond crosses the periodic boundary. The 1–3
distance equals the cross cutoff of 2, while 2–4 remains inside it.
With `bond_style zero`, the only energy comes from Mie pairs. Each shell
is tested alone and together at weights 0.25, 0.5 and 0.75, with and
without shifts. Both `chain-excluded` cases require exact zeros throughout.

## Algorithm

See LAMMPS commit `611ca3b7f8525ba802373b04f9e3d632d515f7e3`,
`src/EXTRA-PAIR/pair_mie_cut.cpp` (`init_one`, `compute`) and `src/pair.cpp`
(`mix_energy`, `mix_distance`). The symmetric table costs O(T²) storage for
T types. With C = n/(n−m) (n/m)^(m/(n−m)), cache A = C ε σ^n, B = C ε σ^m,
nA, mB, the squared radius and optional energy offset. The unshifted
minimum at σ (n/m)^(1/(n−m)) is −ε.

Sixth-power mixing returns equal inputs exactly to keep the cutoff strict.
For adjacent exponents, write D(a,b) = (a+b)(a⁴+a²b²+b⁴). Since
a⁶−b⁶ = (a−b)D(a,b), the mixed gap is the mean of the two diagonal
(nᵢ−mᵢ)D(nᵢ/n,mᵢ/n) divided by D(1,m/n). Scaling by the mixed n cancels
the common fifth power without subtracting rounded means.

Inside the pair cutoff, q = 1/r² is positive, so one vector logarithm
of r² per batch gives both R = exp(−n log(r²)/2) and S = exp(−m log(r²)/2).
For a uniform exponent choice of 12 and 6 use S = q³ and R = S².
The energy is w(AR − BS − offset). Differentiation gives force
w(nAR − mBS)q times the image displacement, where w is the special-bond
weight. The half-list walk accumulates the displacement-force outer product
in the same traversal, linear in the number of neighbor entries.

For close exponents or powers outside the normal floating-point range,
the direct calculation uses x = σ/r, d = n−m and
P = ε n exp((m/d) log1p(d/m)). For x ≤ 1, U = P x^m expm1(d log x)/d.
For x > 1 factor out x^n instead, giving
U = −P x^n expm1(−d log x)/d. On both sides −r U′ = P x^n + m U. This avoids
subtracting nearly equal powers and forming large reciprocal powers.
Cutoff shifts and uncached special pairs use the same calculation.
When x^k is outside the normal range, evaluate P x^k as
exp(log P + k log x). For ε = 2^−1000, σ = 1, r = 1/2, n = 1100 and
m = 6, the closed form gives U = C (2^100 − 2^−994) and
−r U′ = C (1100 × 2^100 − 6 × 2^−994). Check energy, axial forces
and axial virial to 1e−12 relative against this identity because the
unscaled power 2^1100 exceeds double precision range.

For the bulk comparison install both packages in one environment and run

```sh
OMP_NUM_THREADS=1 python -m benchmarks.compare.mie_cut --atoms 46656 --steps 100 --repeats 5
```

The defaults reproduce this binary liquid at reduced number density 0.8.
Use a perfect cube for the atom count to fill the cubic lattice. The script
warms both engines once, then alternates runs with the same seeded positions,
velocities and types, a displacement check each step, skin 0.3 and cutoff
2.5. It times NVE steps including initial evaluation, excludes input
generation and checks final potential energies after every pair of runs.

Run `OMP_NUM_THREADS=1 python benchmarks/compare/mie-cut/replay.py --cuda`
for double precision CUDA parity with both CPU drivers (relative tolerance
1e-9, exact CPU zeros) and the same LAMMPS bounds. Each CUDA warp visits
a packed neighbor tile and uses the resolved coefficient table above.
Rebuilds gather type and row together. Shell weights match partner tags
in the Frame special list before taking powers. The general case shares
log₂(q)/2 between both powers and uses the same factored expression as
CPU for ill-conditioned differences. Work scales with tile count for
bounded shell sizes, with quadratic storage only in the number of types.
