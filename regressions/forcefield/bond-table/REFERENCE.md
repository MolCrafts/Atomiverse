# Linear bond tables

LAMMPS 22 Jul 2025 Update 4 (Python package 2025.7.22.4.0) on one rank,
metal units. From the repository root run

```sh
python tools/lammps_oracle/pin_bond_table.py > regressions/forcefield/bond-table/lammps-20250722.jsonl
python regressions/forcefield/bond-table/proof.py
```

Use the LAMMPS environment for the first command and the installed Atomiverse
package for the second. The [deck and sections](../../../tools/lammps_oracle/inputs/bond-table)
isolate the bonded term. The pin records tag-ordered forces and converts
bond pressure to virial by multiplying by volume / nktv2p. Compare total
and bond energy (eV), every force (eV/Å) and each virial entry (eV,
xx yy zz xy xz yz) at relative tolerance 1e-8, absolute tolerance zero.
Axis-aligned bonds have exactly zero transverse forces and products.
Both Evaluate and zero-step MD must reject the short and long cases.
The malformed keyword and truncated section exercise only the LAMMPS
reader. Constructor tests cover incomplete arrays and reversed knots.
Pass `wrong-force` or `direct` to the replay separately to require failure
from a changed force sample or direct linear resampling of input rows.

[BondTable in LAMMPS](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/MOLECULE/bond_table.cpp)
defines the observable in spline_table, compute_table, uf_lookup and
compute. For N knots, solve two clamped tridiagonal systems, using −F
as the endpoint energy slopes and FP or one-sided secants for the force
slopes. A shared increasing interval index samples both cubics on M
uniform points in O(N + M) work. Only values and forward differences
survive. Extend the last difference by twice the preceding difference
minus its predecessor. For u = (r − lo)/Δ in (−1, M), truncate u toward
zero to get k and add (r − r_k)/Δ times the difference to each value.
This matches linear lookup without the unused second spline fit.
Each resolved bond costs O(1) and contributes F d/r for minimum-image
displacement d and its outer product with d for the virial.

The public constructor takes numerical arrays so callers can supply
tables without a LAMMPS file parser. EQ only describes equilibrium
metadata and does not affect either interpolant.

Run `OMP_NUM_THREADS=1 python benchmarks/compare/bond-table/compare.py`
with both packages available. The alternating comparison times run calls
on the same periodic melt with all special weights one, identical shifted
LJ interactions and two sampled harmonic bond curves. It checks total
and bond energies after each trajectory.
