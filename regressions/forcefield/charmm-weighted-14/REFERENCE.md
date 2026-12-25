# Weighted CHARMM 1–4 interactions

## External reference

LAMMPS stable_22Jul2025 (20250722), one rank, explicit dielectric,
reduced LJ units with Coulomb constant 1. From the repository root run

```sh
python -B tools/lammps_oracle/pin_charmm_weighted_14.py > regressions/forcefield/charmm-weighted-14/lammps.jsonl
python -B tools/lammps_oracle/pin_charmm_weighted_14.py --only lj > regressions/forcefield/charmm-weighted-14/lj.jsonl
python -B tools/lammps_oracle/pin_charmm_weighted_14.py --only coul > regressions/forcefield/charmm-weighted-14/coul.jsonl
```

The script fills `tools/lammps_oracle/inputs/charmm_weighted_14/in.charmm`
with the cross coefficients and ordered torsions in `CASES`. Each line of
`lammps.jsonl` records the version, case, angular energy `edihed`, energies
`[evdwl, ecoul, elong, pe]`, xyz forces in ascending atom ID order and
extensive virial in xx, yy, zz, xy, xz, yz order. The pin uses
`pin_screened_walk.gather` to convert pressure by volume / nktv2p.
Thermo normalization is off. All values come from run 0.

## Observable

See LAMMPS `src/MOLECULE/dihedral_charmm.cpp` (`coeff`, `init_style`,
`compute`) and `src/MOLECULE/pair_lj_charmm_coul_charmm.cpp` (`coeff`,
`init_one`, `extract`) at the tag above. Each record contributes
\(K[1+\cos(n\phi-\delta)]\) to the angular energy irrespective of weight.
For bonded-image displacement \(d=r_1-r_4\), set \(u=1/(d\cdot d)\),
\(s=u^3\), \(A=4\epsilon_{14}\sigma_{14}^{12}\),
\(B=4\epsilon_{14}\sigma_{14}^6\) and \(C=q_1q_4\sqrt u\).
The additional pair energy is \(w[s(As-B)+C]\). Its negative gradient on
atom 1 is \(F_1=w u[s(12As-6B)+C]d\). Atom 4 gets the opposite force,
and the virial gains \(d\otimes F_1\) once. No switch, shift or pair cutoff
applies to this term. Ordinary shell weights are zero.

The ring crosses the periodic x boundary. Sites 1 and 4 are farther apart
than the outer cutoff of 3 even in the bonded image. Sites 7 and 8 form
the only ordinary interacting pair, inside the inner radius of 2.5.

| Case | Distinguishing check |
| --- | --- |
| zero | Angular energy and ordinary dimer only |
| unit | Same angle, full explicit 1–4 cross row |
| mixed | Geometric epsilon and arithmetic sigma from separate diagonals |
| inherited | Explicit cross row omits 1–4 coefficients and inherits ordinary values |
| endpoint_only | Zero K, half-weight 2–5 interaction |
| split | Paths 1–2–3–4 and 4–5–6–1 with weights 0.25 and 0.75 reproduce unit |
| repeated | Reversed Fourier record changes only angular terms |
| shared | 1–4 and 1–9 share atom 1, plus half-weight 2–5 |
| duplicate | Two full records on reversed endpoints contribute twice |

## Replay and limits

Compile `control.cpp` as C++20 linked against `atomiverse`. It replays
only `zero` via public CPU Evaluate with unshifted LJ and Coulomb cuts.
Compare its `pair` to evdwl + ecoul, `pe` and `edihed` separately, then
every force and virial component. Use 1e-8 relative to LAMMPS and 1e-9
relative for FP64 backend parity, with 1e-12 absolute at exact zeros.

For a negative control compare `unit` to `zero` (omission) or `duplicate`
(double counting). Changing ordinary 1–4 scales to 0.5 in the control
also breaks the zero-weight comparison for inside-cutoff shell pairs.

## Weighted replay

The CPU tuple loop and CUDA thread per torsion use the same endpoint
expression. Both recover the bonded image by negating the sum of the
three minimum-image bonds. A singular angle disables only the angular
force. Setup resolves the LJ table once, checks reciprocal special shells
and sums weights by unordered endpoints across evaluators. The CUDA
topology copies happen during setup. The kernel reads resident tables,
combines angular and endpoint forces before scattering, and reduces
the pair energy separately. For T atom types and D torsions the table
uses O(T²) storage and the additional work per evaluation is O(D).
The ordinary neighbor and tile lists are unchanged.

Build the standalone clients from the project root with CMake's project
include hook. Save this as `clients.cmake` outside the source tree.

```cmake
function(charmm_clients)
  set(cases "${CMAKE_SOURCE_DIR}/regressions/forcefield/charmm-weighted-14")
  add_executable(control EXCLUDE_FROM_ALL "${cases}/control.cpp")
  target_link_libraries(control PRIVATE atomiverse)
  add_executable(replay EXCLUDE_FROM_ALL "${cases}/replay.cpp")
  target_link_libraries(replay PRIVATE atomiverse)
  if(ATV_BUILD_CUDA)
    set_source_files_properties("${cases}/replay.cpp" PROPERTIES LANGUAGE CUDA)
    target_compile_definitions(replay PRIVATE CHARMM_CUDA)
    set_target_properties(replay PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  endif()
endfunction()
cmake_language(DEFER CALL charmm_clients)
```

With the usual project dependencies available, run in Bash with `work`
set to the absolute directory containing that file.

```bash
set -eo pipefail
case_dir=regressions/forcefield/charmm-weighted-14
cmake -S . -B "$work/cpu" -DCMAKE_PROJECT_Atomiverse_INCLUDE="$work/clients.cmake" -DATV_BUILD_CUDA=OFF
cmake --build "$work/cpu" --target replay control
cmake -S . -B "$work/cuda" -DCMAKE_PROJECT_Atomiverse_INCLUDE="$work/clients.cmake" -DATV_BUILD_CUDA=ON -DATV_CUDA_PREC_MODE=double
cmake --build "$work/cuda" --target replay
"$work/cpu/control" | grep '^{"case"'
for device in cpu cuda; do
    "$work/$device/replay" | grep '^{"case"' > "$work/$device.jsonl"
    "$work/$device/replay" mutate | grep '^{"case"' > "$work/mutated.jsonl"
    if python "$case_dir/compare.py" "$work/mutated.jsonl"; then exit 1; fi
done
python "$case_dir/compare.py" "$work/cpu.jsonl" "$work/cuda.jsonl"
```

For each of Evaluate and MD run zero, require eight numerical cases and
one rejection in each of the combined, LJ-only and Coulomb-only sets.
The duplicate must fail specifically because total endpoint weight exceeds
one. Its LAMMPS output remains the double-counting control. The mutation
changes the combined unit weight to 0.9 and must fail on total energy.
The comparator checks total, pair and dihedral energy, 27 tag-ordered
force components and six extensive virials, using the tolerances above.
The split case must reproduce unit. Repeated adds angular energy alone.

## Isolating the endpoint in reduced precision

The ordinary dimer uses the nonbonded tile arithmetic. Its energy changes
with precision even in the zero-weight control. To measure the torsion and
its endpoint independently, move atom 8 from x = 11.25 to x = 15, beyond
the dimer cutoff. All charged endpoints, angular terms, shell exclusions
and pair evaluators stay in place. Generate the additional 27 records with
the same LAMMPS version and compare at the same tolerances. Keep the full
deck comparison as a separate check.

```bash
pin=tools/lammps_oracle/pin_charmm_weighted_14.py
{
    python -B "$pin" --isolated
    python -B "$pin" --isolated --only lj
    python -B "$pin" --isolated --only coul
} > "$case_dir/isolated.jsonl"
for device in cpu cuda; do
    "$work/$device/replay" --isolated | grep '^{"case"' > "$work/$device-isolated.jsonl"
    "$work/$device/replay" --isolated mutate | grep '^{"case"' > "$work/mutated.jsonl"
    if python "$case_dir/compare.py" --isolated "$work/mutated.jsonl"; then exit 1; fi
done
python "$case_dir/compare.py" --isolated "$work/cpu-isolated.jsonl" "$work/cuda-isolated.jsonl"
```
