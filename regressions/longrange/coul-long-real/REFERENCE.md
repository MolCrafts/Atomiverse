# Bulk CoulLong and ik PPPM at step zero

Use this case to compare analytic screened Coulomb interactions with LAMMPS
20250722 (2025.7.22.4.0, KSPACE and LEPTON, one rank, double FFT).
Disabling interpolation with `pair_modify table 0` still leaves the
polynomial approximation in `src/KSPACE/pair_coul_long.cpp`,
`PairCoulLong::compute`. With α = 1 and no bonded exclusions the intended
LJ-unit pair energy and force for displacement **r** from j to i are

    U = qi qj erfc(r) / r
    F = qi qj [erfc(r) + 2 r exp(−r²) / √π] r_vec / r³.

The native kernel substitutes a polynomial in 1/(1 + EWALD_P r) times
exp(−r²) for erfc(r). The analytic deck uses `src/LEPTON/pair_lepton.cpp`,
`PairLepton::compute`, to evaluate ±erfc(r)/r and its symbolic derivative.
Types 1 and 2 carry charges +1 and −1. Hybrid runs retain a coul/long
partner at 0.5 for PPPM. Even the smallest possible separation is at least
0.92 / 0.8^(1/3), so the partner contributes zero.

## Input and raw output

[Generator](../../../tools/lammps_oracle/pin_coul_long_real.py) and
[deck](../../../tools/lammps_oracle/inputs/coul_long_real/in.lattice)
use a periodic 36³ checkerboard at density 0.8. The origin site has charge
−1. Tags increase with z fastest. Each coordinate has independent uniform
jitter in ±0.04 lattice spacings from NumPy default_rng(42). Masses are
one and velocities start at zero. Cutoff 2.5, skin 0.3, fixed 80³ grid,
order 5, ik differentiation and α = 1 apply throughout the full runs.

[Raw LAMMPS records](lammps-20250722.jsonl) give extensive energies in
the order evdwl, ecoul, elong, pe. Virials are pressure times volume in
xx, yy, zz, xy, xz, yz order. The fields pr and pk isolate pair and kspace.
The archive includes the first and last tag's force triples. Regenerate
the complete vectors for replay to keep the archive under the file size limit.

| Case | Real (evdwl + ecoul) | elong | pe |
| --- | ---: | ---: | ---: |
| native | −11718.86426230597 | −26167.47542253033 | −37886.3396848363 |
| reciprocal | 0 | −26167.47542253033 | −26167.47542253033 |
| real | −11718.815589919033 | 0 | −11718.815589919033 |
| analytic | −11718.815589919033 | −26167.47542253033 | −37886.291012449365 |
| matched | −11718.815589919033 | −26167.47545243103 | −37886.291042350065 |

The historical CPU total −37886.291012271846 differs from native by
0.04867256. Changing only the real expression accounts for 0.04867239.
For the remaining difference, `src/KSPACE/pppm.cpp`, `PPPM::compute_gf_ik`,
uses 12.5663706 for 4π. Set dielectric d = 12.5663706/(4π) to divide
the reciprocal contribution by d. Lepton coefficients remain unchanged.
The raw matched vector must equal real + reciprocal/d. This also scales
the self energy −Nα/√π in `PPPM::compute`. Add Nα(1/d − 1)/√π =
0.000030078218492409087 to each matched energy to restore the unit
dielectric self term. The cell is neutral and the constant has no force
or virial. The corrected total is −37886.291012271846.

## Reproduce

From the repository root with NumPy, LAMMPS Python and a double precision
Atomiverse installation with MD and KSPACE enabled, run

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pin=tools/lammps_oracle/pin_coul_long_real.py
case_dir=regressions/longrange/coul-long-real
python "$pin"
full=$(mktemp)
python "$pin" --full > "$full"
python "$case_dir/replay.py" "$full"
rm "$full"
python benchmarks/compare/coul-long-real/compare.py
```

The replay uses fresh frames for both `MD.run(frame, 0)` and
`Evaluate.run(frame)` at each cutoff. Subtract the 0.5 result from the
2.5 result to isolate real space. The pair energy field includes mesh
terms, so reading it alone would give the wrong split. The gate is 1e-8
relative on energy, each of 139,968 force components and all six virials
for each split and total, with 1e-12 absolute only at an exact reference
zero. Each output triple gives the worst component, relative error and
absolute residual. Both drivers gave maximum relative errors of 5.944e-9
for force (reciprocal, tag 39032 z), 2.283e-9 for virial (total xy) and
1.553e-16 for energy (real). The native energy and a 1.0001 scaling of
the analytic force must fail. The benchmark warms each engine then alternates
five fresh 20-step NVE runs per case at timestep 0.001, including run setup
and reporting input construction separately.
Each benchmark row reports the raw final potential energy in `pe`. Compare
the matched LAMMPS row’s `pe_corrected` with the CPU row’s `pe`. The benchmark
adds the same constant self-energy correction as the replay after timing ends.
