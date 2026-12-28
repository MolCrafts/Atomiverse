# Tabulated bending

LAMMPS 22 July 2025 Update 4 (20250722, MOLECULE), one rank in metal
units, produced [the reference records](lammps-20250722.jsonl). From
the repository root, run the first command with LAMMPS installed and the
second with Atomiverse and matching molpy.

```sh
python tools/lammps_oracle/pin_angle_table.py > regressions/forcefield/angle-table/lammps-20250722.jsonl
python regressions/forcefield/angle-table/proof.py
```

The pin script uses [the angle tables](../../../tools/lammps_oracle/inputs/angle-table/bend.table)
and [the single-rank deck](../../../tools/lammps_oracle/inputs/charmm_public_proof/in.single)
with two angle types, zero pair interactions and angle-only pressure.
The three-atom cases use BEND on tags 1–2–3. The mixed case adds OTHER
on tags 2–3–4. The tables deliberately specify independent forces.
One supplies FP slopes and one uses secants. EQ affects equilibrium
queries only. The cases include a lookup knot, oblique angles, a periodic
crossing and nearly straight and folded configurations on opposite sides
of the sine floor.

Both Evaluate and zero-step MD must match the unnormalized potential energy
and angle energy (eV), each force in tag order (eV/Å) and the extensive
virial (eV, xx yy zz xy xz yz, from pressure × volume / nktv2p).
The FP64 tolerance is 1e-8 relative with zero absolute allowance.
Changing only the force at 95 degrees, reversing the force column and
replacing cubic resampling with piecewise
linear samples must each fail the same comparison.

## Algorithm

The reference is [AngleTable](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/MOLECULE/angle_table.cpp)
in LAMMPS, particularly coeff, spline_table, compute_table, uf_lookup and
compute, with Angle::ev_tally for the virial. Convert angles to radians,
multiply signed forces by 180/π and FP by (180/π)². Clamp the energy
spline slopes to the negative endpoint forces. Clamp the force spline
slopes to FP or the outermost secants. Even linear lookup starts with
these two splines.

For N input knots and M lookup points a monotone cursor resamples both
columns in O(N + M) time. Spline lookup solves again on the uniform
grid. For each interval of width h, let L and R be the left and right
second derivatives times h²/6, or zero for linear lookup. Expanding the
cubic spline in fractional position b gives

`y₀ + b ((y₁ − y₀ − 2L − R) + b (3L + b (R − L)))`.

Storing both polynomials per interval takes O(M) space and gives constant
time lookup. If the angle equals the nearest grid coordinate (k / (M − 1)) π in radians,
use interval k at b = 0. This avoids rounding from multiplication by 1/h
without snapping nearby angles to a knot. Forming the fraction first
keeps the midpoint exactly at π/2 on odd grids. At 180 degrees a
constant final entry returns the supplied
energy and signed force exactly after unit conversion. This avoids cancellation
when the last polynomial would otherwise be evaluated at b = 1.
For minimum-image legs u and v, clamp their normalized dot product c to
[−1, 1]. Look up energy and signed force q at acos(c). With
a = q / max(0.001, √(1 − c²)), the first force is
a (c u / |u|² − v / (|u| |v|)). Exchange u and v for the third force.
The center balances both forces. Their outer products with the respective
legs give the virial.

## Liquid benchmark

Use [bulk.py](../../../benchmarks/compare/angle-charmm/bulk.py) from a
scratch directory with the same thread count for both programs. Set B
to the absolute script path, L to the LAMMPS Python and P to the
Atomiverse Python. Preparation equilibrates 16,667 bent trimers at
reduced density 0.8 with a 2.5 LJ cutoff, 0.3 skin, harmonic bonds and
a 1,025-point spline table. Each timed call advances the same saved
liquid by 100 NVE steps of 0.002. The timer covers the public run call,
including its internal setup. Input construction is reported separately.

```sh
export OMP_NUM_THREADS=1
"$L" "$B" prepare --atoms 50001 --style table
"$L" "$B" check-lammps --atoms 50001 --style table
"$P" "$B" check-cpu --atoms 50001 --style table
for i in 1 2 3 4 5; do
    "$P" "$B" cpu --atoms 50001 --style table
    "$L" "$B" lammps --atoms 50001 --style table
done
```
