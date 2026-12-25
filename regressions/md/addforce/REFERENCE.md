# Constant force on one atom type

External reference from single-rank LAMMPS 22 Jul 2025 (20250722), metal units.
From the repository root, use that version's Python module to regenerate the
12 output lines in [lammps.jsonl](lammps.jsonl).

```sh
python -B tools/lammps_oracle/pin_addforce.py > regressions/md/addforce/lammps.jsonl
```

The script fills [in.addforce](../../../tools/lammps_oracle/inputs/addforce/in.addforce)
with a zero interaction or shifted LJ (0.2 eV, 1 Å, cutoff 3 Å) and a numeric
force. For each interaction, the control uses zero force, the empty group
selects absent type 3 and the pull selects type 1 (tags 1 and 3).
Tags 2 and 4 are type 2. The oblique pair across the x face contributes to
all six virial components.

In LAMMPS [FixAddForce::init, setup and post_force](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_addforce.cpp),
numeric arguments select the constant path, including the initial force call.
For selected atoms add (0.5, −0.25, 0.125) eV/Å to the existing force and
sum the work `−F · (r + image × L)` in eV, with componentwise image scaling
as in [Domain::unmap](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/domain.cpp).
The CPU implementation filters by type in a single static OpenMP pass over
owned atoms with a scalar reduction. Work is linear in the owned atom count.
The fix contributes energy and no virial.

Each line identifies interaction/group/step. The scalar `pull` is the fix
scalar (thermo `f_pull`, FixAddForce::compute_scalar) and `pe` is total
potential energy. The `force` and signed `image` arrays contain xyz triples
in ascending tag order. Forces come from the final atom array. The fix vector
would instead report the group's force before adding the bias. The extensive
configurational `virial` in eV is `c_pv[1..6] × vol / nktv2p` in xx, yy, zz,
xy, xz, yz order. For example, line 12 gives `lj/pull/0` with
`pull = -16.500000000000004` and `pe = -16.601855863640182` eV.

## Public replay

Build [addforce.cpp](addforce.cpp) as a standalone C++20 client with MD and
Evaluate enabled. For example, point CMake's `CMAKE_PROJECT_Atomiverse_INCLUDE`
at a temporary file containing the following lines, then build target
`addforce` and run the executable without arguments.

```cmake
add_executable(addforce EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/regressions/md/addforce/addforce.cpp")
target_link_libraries(addforce PRIVATE atomiverse)
target_compile_features(addforce PRIVATE cxx_std_20)
```

Match the six Evaluate lines to step 0 and the twelve MD lines to all pins
by case. The control omits the bias. Zero-depth LJ supplies the zero pair
interaction at these finite separations. MD runs zero steps followed by two
one-step continuations for the isolated system (0.001 ps per step). A 0.01 Å
skin triggers rebuilding when the two selected atoms cross opposite x faces.
Their x images must change from (2, −1) to (3, −2) at step 1.

Check all images exactly. Require finite energy, each force and each virial
component within 1e-8 relative to LAMMPS, or 1e-9 between FP64 backends.
Require untouched zeros exactly and allow 1e-12 absolute for other zero
references. Compare the energy difference from the matching control to
`pull` at step 0. At later steps the zero pair potential makes the total
energy equal to the bias energy at the current geometry.

For CUDA, compile the same source as CUDA C++20 with `ADDFORCE_CUDA`
defined and link against the CUDA-enabled library. The kernel assigns one
thread per owned atom. Matching threads add directly to their own fixed-point
force rows. When energy is requested they read the current diagonal cell
lengths on device and evaluate the same unwrapped dot product. Other lanes
supply zero to the CUB block sum. One atomic addition per block accumulates
energy, giving linear work and constant scratch space per block.
