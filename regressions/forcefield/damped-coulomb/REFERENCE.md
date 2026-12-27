# Damped real-space Coulomb

## External reference

LAMMPS 22 Jul 2025 (20250722), one rank, `units lj`, periodic cube of side
16, `pair_style coul/dsf` or `coul/wolf`, damping 0.32 or 0, cutoff 7,
`pair_coeff * *`, `thermo_modify norm no`, `run 0`. Use the native pair
compute for both styles. Wolf disables its single-pair query.

From the repository root, with the matching LAMMPS Python package:

```sh
python -B tools/lammps_oracle/pin_damped_coulomb.py > regressions/forcefield/damped-coulomb/lammps.jsonl
```

The pin uses `tools/lammps_oracle/inputs/coulomb_special/in.special` for
two bonded chains, one wrapped across x, with unit, individually zeroed,
fractional and all-zero shell weights. The edited case zeros charges 7
and 8. The custom case uses dielectric 2 (K = 0.5). The second deck,
`tools/lammps_oracle/inputs/damped_coulomb/in.sites`, isolates a charged
atom and compares ordinary and excluded dimers at a nonaxial interior
point and at 7 − 1/64, 7 and 7 + 1/64.

Each line of `lammps.jsonl` identifies the version, style, alpha and case.
`native.energy` records evdwl, ecoul, elong and pe at step 0.
`values` contains pe, xyz forces in ascending tag order and the extensive
virial xx, yy, zz, xy, xz, yz from `compute p all pressure NULL virial`
multiplied by volume / nktv2p. For example, the isolated charge 0.75 at
alpha 0.32 gives DSF pe = −0.10234986360973851.

## Observable

See LAMMPS stable_22Jul2025, src/pair_coul_dsf.cpp and
src/pair_coul_wolf.cpp, PairCoulDSF and PairCoulWolf methods
`compute`, `init_style` and `init_one`, and src/ewald_const.h.
For damping a, radius R, b = 2a/√π, G(r) = exp(−a²r²) and
H = erfc(aR)/R, both use F = −(H + bG(R))/R. Let D be 1 for DSF
and 0 for Wolf. E = H − DRF. Each owned charge contributes
−K q²(E + b)/2 once, even with no neighbors.

For 0 < r < R, Q = K qi qj, d = 1 − shell weight. Wolf uses A = erfc(ar).
DSF uses t = 1/(1 + 0.3275911 ar) and
A = t(0.254829592 + t(−0.284496736 + t(1.421413741 +
t(−1.453152027 + 1.061405429t))))G(r).

- Pair energy is Q(A − rE − Dr²F − d)/r.
- Force on i is (xi − xj) Q(A + brG(r) + r²F − d)/r³.
- Virial is the displacement–force outer product, counted once.

Zero shell weights leave a damped remainder. At and beyond R the pair
vanishes. The exact cutoff erfc differs from the interior DSF polynomial.
Wolf shifts the force independently of the energy. The printed forces
therefore need their own comparison.

## Public replay

For the Python replay, install the FP64 extension with POTENTIALS,
NEIGHBOR and EVALUATE and its matching molpy. The CPU zero-step MD replay
requires `ATV_BUILD_MD=ON`. Both CUDA replays require `ATV_BUILD_CUDA=ON`
and `ATV_BUILD_MD=ON`, including `--device cuda` alone. That command uses
Evaluate, whose CUDA neighbor and damped Coulomb setters are built with MD.

From the repository root run

```sh
export ATV_LOG_LEVEL=warn
client=regressions/forcefield/damped-coulomb/replay.py
python -B "$client"
python -B "$client" --driver md
python -B "$client" --device cuda
python -B "$client" --device cuda --driver md
```

Each invocation checks all 68 keys. The default is CPU `Evaluate.run(frame)`.
MD uses velocity Verlet with `run(frame, 0)` and requests the CUDA virial
through a pressure recorder writing to the null device. For the edited
case it reuses the driver and Frame, resolves the bond endpoints by tag
after sorting and zeros the last two charges by tag. Each line reports
the values and the largest fraction of the allowed error. A missing key,
nonfinite value or excess error fails the comparison.

For the C++ replay, configure an FP64 build with EVALUATE, NEIGHBOR and POTENTIALS and
`-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/regressions/forcefield/damped-coulomb/replay.cmake"`.
Build the optional `damped_replay` target and run it with
`ATV_LOG_LEVEL=off`. The client uses `Evaluate::run(Frame&)` with skin
0.5, maps forces by tag and reruns the mixed case after charge edits.
Match all 68 rows by style, alpha and case. Compare each energy and force
component and all six virial components to LAMMPS at 1e−8 relative. Use 1e−12 absolute only for exactly zero references.
FP64 backend comparisons use 1e−9 relative for all components with the
same zero convention.

With CUDA enabled, also build and run `damped_replay_cuda` from the same
source. Each tile lane evaluates the factors above in double precision
after the image, mask and cutoff tests. The shell correction uses the
packed rows and Frame tags. A separate block reduction sums owned q²
when energy is requested. With bounded shell sizes, the work scales with
the neighbor tiles plus the number of owned atoms.
