# Switched ZBL nuclear repulsion

Run from the repository root with the single-rank LAMMPS 20250722 Python
module and the built Atomiverse Python package available.

```bash
python tools/lammps_oracle/pin_zbl.py > regressions/forcefield/zbl/pin.jsonl
python benchmarks/compare/zbl/replay.py
python benchmarks/compare/zbl/bulk.py --engine cpu
python benchmarks/compare/zbl/bulk.py --engine lammps
OMP_NUM_THREADS=1 python benchmarks/compare/zbl/compare.py --steps 100
```

The generator formats `tools/lammps_oracle/inputs/zbl/in.zbl` for a periodic
12 Å cube in metal units. Types 1 and 2 have nuclear charges 8 and 14.
The explicit 1–1, 1–2 and 2–2 coefficients use inner 1 Å and outer 3 Å.
Each JSON line gives the LAMMPS version, case, atoms in tag order
(Z, x, y, z) and unmodified run-zero output. The values are total energy
(eV), atom-major Cartesian forces (eV/Å), and pair pressure times volume
converted to eV in xx, yy, zz, xy, xz, yz order. Cases cover reversed
species, a periodic image, both sides of each switch boundary,
separations of 2.99, 2.999 and 2.9999 Å inside the cutoff and a
216-site disordered periodic mixture.

Both public drivers must match each nonzero entry within 1e-8 relative
and reproduce zeros exactly. Every observable is linear in the bare
Coulomb constant for a fixed geometry. The replay converts the printed
numbers by 14.399645478487878 / 14.399645 (Atomiverse SI constants over
LAMMPS metal from update.cpp, in eV Å). Removing the constant shift in
the pair kernel must fail the oblique dimer energy and the derivative
test at the cutoff.

## Algorithm

See LAMMPS stable_22Jul2025 `src/pair_zbl.cpp` (set_coeff, e_zbl, dzbldr,
d2zbldr2 and compute) and `src/pair_zbl_const.h`. With the screening
function and length defined in the [Python guide](../../../docs/user-guide/python.md#zbl-nuclear-repulsion),
let R be the outer radius, h the switch width and V the unswitched potential.
Evaluate the following derivatives at R.

```text
A = (-3 V' + h V'') / h²
B = ( 2 V' - h V'') / h³
C = -V + h V'/2 - h² V''/12
t = max(0, r - inner)
U = V(r) + C + t³ (A/3 + B t/4)
F_i = -(V'(r) + t² (A + B t)) (r_i - r_j)/r
```

These coefficients cancel energy, slope and curvature at R. At the
inner boundary the polynomial starts at third order. The constant
therefore applies throughout the core. All unordered species pairs are
prepared at setup so incoming ghost species can index either row directly.

For each unordered pair of locally present species with R/a ≤ 64,
setup divides squared distance into 1024 uniform intervals of width w.
One cache line stores eight Taylor coefficients of the **switched**
energy per interval. With y the interval center and u = (r² − y)/y,
each screened term f = K c exp(−λr)/r satisfies
4(1 + u) f″ + 6 f′ = λ² y f, with derivatives taken in u. Thus

```text
L = λ sqrt(y)
c₀ = f(sqrt(y))
c₁ = −(1 + L) c₀ / 2
cₙ = (L² cₙ₋₂ − (n−1)(4n−2) cₙ₋₁) / (4n(n−1))
```

Sum the four series and add C. Above the onset, add the quartic at
the center and integrate its derivative in u, y (A t² + B t³)/(2r),
using the binomial series of r and 1/r. Rescale coefficient n by
(w/y)ⁿ. The pair loop evaluates the polynomial and its derivative in
v = (r² − y)/w together by Horner recurrence. The Cartesian force
factor is −2 (dU/dv)/w. This avoids square roots and exponentials
in the tabulated region and keeps force consistent with energy.

The first 64 intervals use direct exponentials to keep |u| ≤ 1/129
in the expansion. Intervals touching the switch onset or extending into
the last 1/64 of the switch also use direct evaluation. The former can
straddle two polynomials and the latter lose precision as the energy
vanishes cubically. Incoming species without tables and R/a > 64 use
the same direct formula. Separate products and sums preserve LAMMPS
cutoff cancellation before the Coulomb scale conversion. Setup costs
64 KiB per tabulated species pair plus the fixed switch table. Each
neighbor visit costs constant time. The interval-edge unit test checks
both sides of every interior boundary against direct evaluation for
Z = 1 and 118 at the same 1e-8 relative tolerance.

Each bulk command runs one engine on the same input. The comparison uses 46,656 atoms at 0.08 Å⁻³ with identical seeded
displacements, velocities, masses, a 0.3 Å skin and a 1e-6 ps step.
It alternates five single-thread NVE runs and records the load and
final energies. The fixed-geometry replay is the component accuracy gate.
