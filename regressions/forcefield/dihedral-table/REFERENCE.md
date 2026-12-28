# Periodic linear and cubic dihedral tables

The single-rank oracle is LAMMPS 22 July 2025 Update 4 (Python package
2025.7.22.4.0, version 20250722). From the repository root, use its
Python environment for the first command and a matching Atomiverse and
molpy installation for the second.

```sh
python tools/lammps_oracle/pin_dihedral_table.py > regressions/forcefield/dihedral-table/lammps-20250722.jsonl
python -u regressions/forcefield/dihedral-table/proof.py
```

The pin script fills `tools/lammps_oracle/inputs/dihedral-table/in.single`
with positions and one-based (type, i, j, k, l) tuples and selects sections
from `torsions.table`. The JSON lines record those inputs, total and
dihedral energies (eV), tag-ordered forces (eV/Å) and the dihedral virial
(eV, xx yy zz xy xz yz). The latter is LAMMPS's pressure vector times
volume divided by `nktv2p`. Only torsions contribute. Both public drivers
must match each nonzero component to 1e-8 relative and each zero exactly.
The axis-aligned plane cases have no y forces and the first two forces are
normal to the xy plane. At exact planarity all forces are normal to it and
the virial vanishes by torque balance.

The irregular knots cross zero. RAD and DEG describe the same table,
PERTURB scales only the torques by 1.15, SHIFT adds 3 eV to every energy
and NOFORCE omits torque. Reversal, reflection, an image crossing, shared
atoms of different types, and both sides of zero and π exercise orientation
and periodic interpolation. Six separate LAMMPS instances reject an invalid
grid, unordered or repeated knots, a full turn, inconsistent torque and a
single knot. Each must also fail construction in Python.

## Method

See LAMMPS tag `stable_22Jul2025_update4`, `src/MOLECULE/dihedral_table.cpp`
(`spline_table`, `cyc_lin`, `compute_table`, `Phi`, `compute`) and
`dihedral_table.h` (`uf_lookup`). For each type, reduce angles modulo 2π
and advance a cyclic cursor starting at the smallest reduced knot. The
interval containing grid point j gives both columns by linear interpolation.
This takes O(N + M) work for N samples and M grid points and needs no
spline coefficients. The LAMMPS consistency estimate simplifies to
(E[i−1] − E[i+1]) / (φ[i+1] − φ[i−1]) with periodic neighbors. When both
torques are nonzero, ratios outside [0.5, 2] count as disagreements. Reject
more than half the knots in disagreement if there are also more than two.

For NOF use (E[j−1] − E[j+1]) / (2Δ) after resampling, with Δ = 2π/M.
Each entry holds E, torque and both forward differences including the
closing interval. For u = atan2(sin φ, cos φ) / Δ wrapped into [0, M),
interpolate each column at the fractional part of u in constant time.
The force is torque times the signed angle gradient. Minimum-image bond
vectors give the virial relative to atom j. Replacing torque by the
negative slope of the energy cell fails the RAD force comparison.

## Periodic cubic interpolation

For spline mode the same RAD, DEG, PERTURB, SHIFT and NOFORCE cases use
LAMMPS `cyc_spline` and `cyc_splint`. With cyclic widths h and secant
slopes s, the knot curvatures c satisfy

    h[i-1] c[i-1] + 2(h[i-1]+h[i]) c[i] + h[i] c[i+1] = 6(s[i]-s[i-1]).

Eliminating the first N−1 variables while retaining the last column
preserves the periodic coupling in linear work and storage. Solve once
on the signed input knots and again on the uniform grid for each supplied
column. Store the uniform cubic coefficients in bin coordinates for
Horner evaluation. NOF uses the analytic negative energy derivative times
M/(2π) to recover torque per radian. Each lookup costs constant time.

## Chain benchmark

With both packages installed, run
`OMP_NUM_THREADS=1 python -u benchmarks/compare/dihedral-table/compare.py`.
Set `SPLINE=1` for the cubic case. After a warm-up, five alternating pairs use the same 50,616 particles, density 0.85,
74-site zigzag chains, harmonic bonds and 48,564 overlapping torsions of
two types. Both use shifted LJ at the minimum, unit special-pair weights,
skin 0.3 and 100 velocity Verlet steps of 0.002 in LJ units. Each trial
reports setup separately from the public run and checks final total and
dihedral energies. Setup includes reading the generated data in LAMMPS or
creating the Frame in Atomiverse. Common input generation is excluded.
