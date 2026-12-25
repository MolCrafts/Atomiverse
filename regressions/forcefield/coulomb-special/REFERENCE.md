# Coulomb special pairs

Each line of `lammps.jsonl` is one record printed by the pin script using
LAMMPS 20250722 (`stable_22Jul2025`, one rank). From the repository root,
with the LAMMPS Python module and the MOLECULE, KSPACE and LEPTON packages,
reproduce the archive with

```sh
python -B tools/lammps_oracle/pin_coulomb_special.py > regressions/forcefield/coulomb-special/lammps.jsonl
```

Match by `style` and `case`. Compare every component of `values` with relative
error at most 1e-8 for nonzero references and absolute error at most 1e-12
for zeros. The values are total potential energy, xyz forces in ascending
atom ID order and extensive virials xx, yy, zz, xy, xz, yz. Each raw replay
stores `energy` in the order `evdwl ecoul elong pe`, plus `force` and `virial`.
The script reads `run 0` with `thermo_modify norm no`, gathers forces by ID
and multiplies `compute p all pressure NULL virial` by volume divided by
`nktv2p`. All quantities use reduced LJ units.

## Inputs

The template `tools/lammps_oracle/inputs/coulomb_special/in.special` fixes the
positions and bonds in a periodic cube of side 16. The charges by ID are
(0.75, −0.5, 0.5, −0.75, 0.625, −0.625, 0.25, −0.25). The chain 1–2–3–4
crosses the x boundary. In chain 5–6–8, pair 6–8 lies beyond the cutoff 7.
The unbonded pair 1–7 lies exactly at the cutoff. Zero bond forces isolate
the Coulomb terms.

| Case | 1–2 | 1–3 | 1–4 | Other settings |
| --- | ---: | ---: | ---: | --- |
| ordinary | 1 | 1 | 1 | |
| s12 | 0 | 1 | 1 | |
| s13 | 1 | 0 | 1 | |
| s14 | 1 | 1 | 0 | |
| mixed | 0.25 | 0.5 | 0.75 | |
| zero | 0 | 0 | 0 | |
| edited | 0.25 | 0.5 | 0.75 | Charges 7 and 8 set to zero |
| custom | 0.25 | 0.5 | 0.75 | Cut only, dielectric 2 |

The `composed` cut case translates the cell by 1.5 along x to put the
wrapped chain into a single image, then replicates it twice along each
axis. Two independent cut evaluators act on these 64 atoms. Their reference
is the componentwise sum of the native `ordinary` and `mixed` replays of
the replicated cell. This checks that one evaluator's exclusions do not
affect the other. This record has 199 components and the others have 31.

## LAMMPS replays

For `cut`, `native` is the direct `coul/cut 7` result with the specified
`special_bonds coul` weights. For `long`, each record retains three replays
at the same charges with `pair_modify table 0`, Ewald splitting parameter
0.32 and `kmax/ewald 8 8 8`.

- `overlay` uses ordinary weights and
  `pair_style hybrid/overlay coul/long 0.5 lepton 7`. Every separation
  exceeds 0.5, so the Coulomb substyle enables Ewald with no direct pairs.
  Lepton evaluates and differentiates `qi*qj*erfc(0.32*r)/r` for each
  charge-type pair. Its energy appears in `evdwl`.
- `ordinary` and `weighted` both use native `coul/long 7`. Their difference
  isolates the unscreened special-pair correction because the approximation
  to erfc and the reciprocal contribution are identical in both runs.

For each energy, force and virial component, the screened reference is
`overlay + (weighted - ordinary)`. This preserves the exact erfc expression
and counts the Ewald contribution once.

See the `compute` methods in LAMMPS
[`pair_coul_cut.cpp`](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/pair_coul_cut.cpp),
[`KSPACE/pair_coul_long.cpp`](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/KSPACE/pair_coul_long.cpp),
[`KSPACE/pair_lj_cut_coul_long.cpp`](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/KSPACE/pair_lj_cut_coul_long.cpp)
and [`LEPTON/pair_lepton.cpp`](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/LEPTON/pair_lepton.cpp).

## Public replay

Compile `coulomb.cpp` as C++20 against `atomiverse` in double precision.
Run with `ATV_LOG_LEVEL=off` to emit JSON lines. The client uses
`Evaluate::run(Frame&)` and resolves the output rows by tag. The edited
case reuses the mixed evaluator and Frame after changing two charges.
For the Ewald sum, the accuracy places the squared reciprocal index cutoff
at 64.5, including exactly the integer modes with squared norm through 64.

For a shell weight s and B = k qᵢ qⱼ / r the cut energy is sB. With
x = αr the screened energy is B [erfc(x) − (1 − s)]. The radial force
multiplier on the displacement is the energy divided by r², plus
2Bx exp(−x²) / (√π r²) for the screened style. The reciprocal term
retains its ordinary weight. The correction uses the existing neighbor
walk, with one lookup per surviving charged pair and no additional walk.

### Python replay

Use both `Evaluate.run(frame)` and `MD.run(frame, 0)` with reduced LJ units,
`NeighborList(7, 0.5)` and, for MD, `VelocityVerlet(1e-5)`. Call
`sim.set_barostat(BerendsenBarostat(0.0, 0.5, 1e-5))` before the zero-step
MD run to request the virial. With no integration steps the barostat
never rescales the box. Supply the three
weights in shell order to `CoulCut(7, s12, s13, s14)` (add `coulomb=0.5`
for `custom`) or to `CoulLong(0.32, 7, s12, s13, s14)`. Pair the latter with
`KSpaceEwald(0.32, exp(-64.5 * (pi / (16 * 0.32))**2))`.

For each driver and device, concatenate `frame.meta["energy"]`, the
`fx, fy, fz` triples sorted by atom tag and all six entries of
`frame.meta["stress"]` in xx, yy, zz, xy, xz, yz order. These are extensive
virials, so no volume conversion is needed on the Atomiverse side. Compare
all 31 components (199 for each evaluator order in the replicated cell)
against the same pins and apply the same FP64 device tolerances as in C++.

## Cutoff and topology controls

The mixed-weight cases `inside`, `boundary` and `outside` add bonds 1–4
and 1–7. Closing the ring makes 1–4 a first-shell pair even though a
three-bond path also connects it. The minimum image of 1–7 crosses the
periodic boundary at distances 6.999, 7 and 7.001 respectively. Only the
first enters the real-space sum. The client emits a second evaluation
of `composed` as `reverse` with the ordinary evaluator installed first.
Compare both with the same composed pin.

For CUDA compile the client as CUDA C++20 with `COULOMB_CUDA` defined.
Compare with the FP64 CPU result at 1e-9 relative per nonzero component
and 1e-12 absolute for zeros. The tile walk tests squared distance before
looking up the partner tag in the current row's nearest-shell list. These
lists come from `Frame::build_special_list()` and follow row permutations.
Unit weights bypass the search. For P accepted pairs and maximum list
width S the force work after distance screening is O(P(1 + S)), with
O(N) gathered charges and row numbers in addition to the existing Frame
and tile storage. No evaluator changes a shared neighbor mask.

For screened pairs the same subtraction from erfc applies to the first
and second radial derivatives. The bare correction has zero Laplacian
away from the origin. The reciprocal sum uses ordinary charges, as in
LAMMPS `KSPACE/ewald.cpp`, `Ewald::compute`. For each nonzero mode g the
full ±g sum contributes 2πk exp(−g²/(4α²)) |Σ qⱼ exp(i g·rⱼ)|²/(Vg²).
Subtract kαΣ qⱼ²/√π for self interaction. All cases are neutral.
