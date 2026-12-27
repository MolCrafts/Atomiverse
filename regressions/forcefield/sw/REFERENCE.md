# Stillinger–Weber silicon and gallium nitride

## External reference

LAMMPS 22 July 2025 (20250722), single rank, metal units, Newton on.
Run `python tools/lammps_oracle/pin_sw.py` from the repository root with
the LAMMPS Python package installed. Its stdout is
[lammps-20250722.jsonl](lammps-20250722.jsonl). Each line identifies the
case, ordered type mapping, angular switch, program version and SHA-256
of the potential and generated deck (before substituting the local path).
The exact inputs are `tools/lammps_oracle/inputs/sw/in.sw` and `cases`.
Headers give the case name, type mapping, box lengths, xy/xz/yz tilts in
angstrom and atom count. Each following line gives type and Cartesian
coordinates in angstrom, in ascending tag order.

The GPL-2.0 LAMMPS distribution supplies the parameter files. The compiled
table in `include/atomiverse/potentials/internal/sw_tables.h` transcribes
their numerical parameters, with zero cutoff tolerance.

- `Si.sw`, F. H. Stillinger and T. A. Weber, Phys. Rev. B **31**, 5262
  (1985), DOI 10.1103/PhysRevB.31.5262. The CPU lookup uses the file's
  −0.333333333333 cosine. Substituting exact −1/3 can shift small residual
  forces when the angular contributions nearly cancel.
- `GaN.sw`, A. Béré and A. Serra, Phil. Mag. **86**, 2159 (2006).
  Mixed legs use the file's rounded epsilon 1.6136914 eV. Both permutations
  use that same value.

## Public comparison

Compile [sw.cpp](sw.cpp) with C++20 against the double-precision
`atomiverse` target with MOLPY, POTENTIALS, NEIGHBOR and EVALUATE enabled.
Run `ATV_LOG_LEVEL=off ./verify_sw < tools/lammps_oracle/inputs/sw/cases`.
The client permutes Frame rows, sets atomic numbers explicitly and runs
`cpu::Evaluate` twice for each case and switch. Match each pass by
`case` and `threebody`. The `values` array contains potential energy (eV),
xyz forces (eV/Å) by ascending tag and the six extensive virials (eV) in
xx, yy, zz, xy, xz, yz order. The pin uses virial-only pressure times
volume divided by LAMMPS's nktv2p. Compare each component and the
componentwise on-minus-off difference with relative tolerance 1e−8.
For a mathematical zero or cancellation residual of magnitude at most
1e−12, require absolute error at most 1e−11 in the same units.
FP64 backend comparisons use 1e−9 relative with the same zero rule.

The dimers isolate pair ownership and the cutoff. The trimer, distorted
cluster, boundary crossing, tilted cell, repeated images and 39-atom
padded case exercise the angular term. The GaN cluster and its reversal
cover both centers, all eight ordered triples and exchanged type mappings.

## Algorithm

Reference source: LAMMPS stable_22Jul2025,
`c7ae612a9497437412cb787b78769570f48653dd`,
`src/MANYBODY/pair_sw.cpp` (PairSW::setup_params, compute, twobody,
threebody) and `src/pair.cpp` (ev_tally and ev_tally3).
For a leg of length r let R = aσ, h = 1/(r−R). Reject r ≥ R.
The pair energy is Aε[B(σ/r)⁴−1]exp(σh). Tag parity and then z,y,x
image order select one owner. Every retained image remains an angular leg.

For outward vectors u,v of lengths r,s, let c = u·v/(rs),
δ = c−cos θ₀ and P = λε exp(γ₁σ₁h₁) exp(γ₂σ₂h₂).
The angle contributes E = Pδ² once per unordered neighbor pair.
Differentiating gives the first neighbor force
u[Eγ₁σ₁h₁²/r + 2Pδc/r²] − v 2Pδ/(rs).
Exchange the legs for the second force and subtract both from the center.
The angle virial is the sum of the two outward displacement–force outer
products. The pair virial uses its displacement and radial force.

A thread caches displacement, inverse distance, exponential and radial
coefficient for each accepted leg in batches of 64. A single batch costs
O(z) exponentials for z neighbors. Longer rows revisit later batches for
cross terms only, with O(z + z²/64) exponentials, O(z²) angle work and
bounded scratch. Pair tallies occur only on the primary traversal.

## CUDA comparison

Compile the same client as CUDA C++20 with `SW_CUDA` defined. Feed the
same inputs to `cuda::Evaluate` and compare by tag as above.

The device walks the full cluster CSR twice. The first pass counts
legs per center and a CUB exclusive scan assigns disjoint ranges for the
second pass. For displacement d and radius R, each allowed translation
satisfies |(H⁻¹d)ₐ + nₐ| ≤ R ‖rowₐ(H⁻¹)‖ by Cauchy–Schwarz.
The Cartesian cutoff removes the extra candidates. A unique image needs
only fractional rounding. Self translations retain their own moments.

A warp owns a center. Row order selects one orientation per pair, with
lexicographic translation order breaking self ties. Symmetric pair
tables make this equivalent to tag parity. Lane j streams k > j, sums
the force on j and deposits each k force. The subgroup reduces the
negative leg sum for the center. Six image moments and energy reduce
through block partials. For bounded image multiplicity the work is
linear in candidate pairs plus the sum of squared coordination counts,
with linear storage in centers and accepted legs.

## Python replay and bulk comparison

From the repository root with the double-precision Python extension and
matching molpy installed, run `python regressions/forcefield/sw/sw.py`.
The client uses the same deck and tolerances as the C++ comparison. It
permutes all atom columns together, checks the returned tags and compares
both calls on the same frame to each of the 22 pins. It also checks all
11 angular differences on each pass. The replay defaults to warning-level logging.
Each JSON line gives the case, mode,
pass index (`repeat`), LAMMPS version and values in the order above.

With LAMMPS 20250722 also importable, run
`OMP_NUM_THREADS=1 python -m benchmarks.compare.sw-lammps.compare`.
The standalone comparison uses periodic liquid Si (48,668 atoms at
0.055 atoms/Å³) and displaced zinc blende GaN (46,656 atoms). LAMMPS
prepares Si with full Si.sw interactions and a 2 fs timestep. The NVT
target falls from 3000 to 2200 K over 2 ps and stays at 2200 K for 2 ps.
The output reports preparation time, final temperature and mean squared
displacement over the hold. Both angular settings and both engines use
the same final coordinates. Each mode rebuilds
neighbours with a 0.3 Å skin on every single point. One warmup precedes
five alternating measurements. Setup and observable checks are outside
the timed calls. Both the bulk comparison and the pins
use the unmodified LAMMPS files.
