# Isolated PBE-D3(0), two-body correction

The external limits are absolute errors of 1e-8 Ha in energy and 1e-6
Ha/Bohr in **each** gradient component, including zeros. Require exact
zero for the atom and the pair outside 60 Bohr. For FP64 backend parity
require 1e-9 relative to each nonzero CPU value and 1e-14 absolute in
atomic units for a zero CPU value. Keep signed residuals before rounding.

## External reference

Use simple-dftd3 1.7.0 directly, the library behind PySCF's
`DFTD3Dispersion(..., xc="pbe", version="d3zero", atm=False)`. The offline
PySCF installation lacks the dispersion plugin. Regenerate from the root
with the executable on PATH.

```sh
python tools/pyscf_oracle/pin_molecular_d3_zero.py \
  --inputs tools/pyscf_oracle/inputs/molecular_d3_zero \
  --output regressions/scf/dispersion/molecular-d3-zero/pins.jsonl
```

Each deck runs in an empty directory as
`s-dftd3 INPUT.xyz --zero pbe --grad gradient.txt --json result.json --noedisp`.
The `energy` and `gradient` fields of [pins.jsonl](pins.jsonl) are the JSON
output values, regrouped into XYZ triples in input order. Coordinates are
in Å. For example, the triangle gives −0.0008111728569130414 Ha. Adding
`--atm` gives −0.0008100438260610179 Ha. The final record with s9=1 is
only a negative control. All others use s9=0, s6=1, s8=0.722, rs6=1.217,
rs8=1, α6=14 and α8=16. No SCF, basis, periodic images or stress enter
this isolated correction.

## Public Python replay

With HF and Evaluate enabled in the Python extension, run the following
from the repository root.

```sh
python regressions/scf/dispersion/molecular-d3-zero/replay.py
```

The client uses `av.Evaluate(device="cpu", units="metal")` with
`av.D3Zero()`. It checks all ten two-body decks before and after a
1.25 Å translation in y, including the reversed atom order and cutoff
checks below. Divide eV by 27.211386245988 for Ha and divide the negated
forces in eV/Å by that factor and 1.8897261245650618 for Ha/Bohr.
The JSON lines give signed energy and gradient errors. The ATM triangle
must miss the energy limit and reversing the dimer force sign must miss
the gradient limit.

## Public C++ replay

Build [evaluate.cpp](evaluate.cpp) as a standalone C++20 client linked to
`atomiverse` with HF and Evaluate enabled. For example, pass an absolute
path to a local CMake include via `-DCMAKE_PROJECT_Atomiverse_INCLUDE=...`
containing the following lines and build target `d3_evaluate`.

```cmake
add_executable(d3_evaluate "${CMAKE_SOURCE_DIR}/regressions/scf/dispersion/molecular-d3-zero/evaluate.cpp")
target_link_libraries(d3_evaluate PRIVATE atomiverse)
target_compile_features(d3_evaluate PRIVATE cxx_std_20)
```

For each pin pass the atom count followed by rows of elemental Z and
Cartesian coordinates in Å on stdin. With `ATV_LOG_LEVEL=off`, each output
line is a JSON array of energy and flattened forces in atomic units.
Compare the forces with the **negative** gradient. The second pass translates
the same Frame by 1.25 Å in y. The mixed and swapped decks reverse the atom
order. The cutoff decks straddle 40 and 60 Bohr by 0.001 Bohr. For those
with nonzero reference energy also require negative energy within 1e-8
relative, so dropping the small tail fails. The `bj` argument substitutes
BJ damping for the mixed-deck negative control. Omitting the final CN force
pass must fail the dimer gradient. The `single` argument runs just once
for the scientific benchmark (`d3zero.pbe.forces` with both executables
on PATH).

## Calculation

Reference source [simple-dftd3 1.7.0](https://github.com/dftd3/simple-dftd3/tree/84cb7cddd8d6669c4ecd59b06d53e0d373656239/src/dftd3)
uses `ncoord.f90` for coordination and its derivative, `model.f90` for
`weight_references` and `get_atomic_c6`, and `damping/zero.f90` for
`get_dispersion_derivs`. The molecular reference uses the pair radius
from `data/vdwrad.f90` converted to Bohr. For each pair precompute
\(q=3(r2r4)_i(r2r4)_j\) and the two squared scaled radii. With
\(f_n=[1+6(rs_n R_0/r)^{α_n}]^{-1}\), set
\(T_6=s_6 f_6/r^6\) and \(T_8=s_8 q f_8/r^8\).
The energy is \(-C_6(T_6+T_8)\). Its direct force on i is
\(C_6 (r_i-r_j)\sum_n T_n[α_n(1-f_n)-n]/r^2\).
Contract both derivatives of the interpolated C6 in the same pair loop.
The final coordination pass adds the force from differentiating the
normalized reference weights through both coordination numbers. The
independent CN and pair cutoffs have zero smoothing width. Three serial
pair passes take quadratic time with linear atom storage and fixed
element tables.

## CUDA replay

Compile the same client as CUDA C++20 to select `cuda::Evaluate`. In the
CMake include above, add the following target after CUDA is enabled.

```cmake
configure_file("${CMAKE_SOURCE_DIR}/regressions/scf/dispersion/molecular-d3-zero/evaluate.cpp"
               "${CMAKE_BINARY_DIR}/d3_evaluate.cu" COPYONLY)
add_executable(d3_evaluate_cuda "${CMAKE_BINARY_DIR}/d3_evaluate.cu")
set_target_properties(d3_evaluate_cuda PROPERTIES CUDA_STANDARD 20)
target_link_libraries(d3_evaluate_cuda PRIVATE atomiverse)
```

Use the same decks, translations and tolerances. The 100 Å cubic box
and 32 Å neighbor cutoff with 0.5 Å skin cover both physical cutoffs.
Each edge must exceed twice the search radius and leave more than the
search radius after subtracting twice the largest displacement from
atom zero on that axis. This conservative test excludes image contacts.

Each warp traverses one row of the full directed cluster list. Lanes
exchange unwrapped coordinates and atom indices, ignoring classical
exclusion masks. Each lane owns one atom's CN, normalized reference
weights, direct force and derivative of the energy with respect to CN.
Both directions contribute half the pair energy to a block reduction.
The final traversal adds the full chain force using the sum of the two
CN derivatives. For fixed reference count the cost is linear in atoms
plus candidate tiles, with linear atom scratch and fixed element tables.
