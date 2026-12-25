# Langevin and constant electric field under rRESPA

External reference from single-rank LAMMPS 20250722 (stable_22Jul2025).
Run from the repository root with the LAMMPS Python module installed.

```sh
python tools/lammps_oracle/pin_respa_fixes.py > regressions/md/respa-fixes/lammps-20250722.jsonl
python tools/lammps_oracle/pin_respa_fixes.py --ramps ramps.npy
cmake -S . -B build -DATV_BUILD_CUDA=ON -DATV_BUILD_MD=ON \
    -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/benchmarks/compare/respa-fixes/clients.cmake"
cmake --build build --target respa_cpu respa_cuda
build/respa_cpu > cpu.jsonl
build/respa_cuda > cuda.jsonl
python benchmarks/compare/respa-fixes/replay.py ramps.npy cpu.jsonl cuda.jsonl
```

The templates in `tools/lammps_oracle/inputs/respa-fixes/` use a single
uninterrupted run from step zero per checkpoint. This version's
`src/run.cpp` rejects `pre no` with rRESPA. Each prefix has the same seed and
explicit ramp span. The client compares one run of 12 steps with a continued
Frame at checkpoints and a separate 3 + 4 + 5 run. For CPU alone omit the
CUDA target, executable and last argument, and disable CUDA at configure time.

At step zero LAMMPS fix setup leaves the selected level in the force array.
The setup pin therefore puts both physical terms on the outer level to
expose the total. Production always starts with split levels, so the first
kick also checks the stored setup forces. The client scales the input field
by 23.060549 divided by the real-unit electric-field conversion to match
LAMMPS qe2f. Kinetic energy is archived for context. The comparison checks
potential energy, virial, positions, velocities and forces.

## Deterministic pins

[Printed JSON lines](lammps-20250722.jsonl) from `in.drag` cover all combinations of
zero-temperature drag and constant field. Each contains potential and kinetic
energy (kcal/mol), configurational virial (pressure times volume divided by
nktv2p, kcal/mol, xx yy zz xy xz yz), then ID-ordered xyz positions (Å),
velocities (Å/fs) and forces (kcal/mol/Å). Require 1e-8 relative per scalar
against LAMMPS and 1e-9 between FP64 backends. Only zero references use
1e-12 absolute error.

LAMMPS `src/respa.cpp` (Respa::setup, recurse, sum_flevel_f) stores a
harmonic bond at level one and shifted LJ at the second level. As in
`src/fix_efield.cpp` (setup, post_force_respa), the outer field contributes
qE and energy −qE·r_unwrapped with no field virial. As in
`src/fix_langevin.cpp` (setup, post_force_respa, post_force_templated,
compute_target), drag is −mv/(damp·ftm2v). Setup uses the initial temperature
and production uses the completed outer step. One linear pass over atoms
per outer force evaluation adds drag and independent Gaussian noise using
the outer timestep, irrespective of inner subdivisions. LAMMPS uses
centered uniform draws, so only their moments are compared across engines.
The CPU tagged Gaussian stream and CUDA Philox keep the original random
counter separate from the temperature clock. Reinitializing forces at step
N reuses production counter N − 1. At step zero, unsigned subtraction
selects the draw preceding the first production kick. Seeds are 12345–12352 for
LAMMPS and 23456–23463 for Atomiverse.

## Stochastic checks fixed before comparison

Use 4096 unit masses in LJ units, damping 1, dt 0.004 and T = 1 + 2 step/12.
For each schedule and checkpoint (0, 1, 2, 12), pool eight seeds (98304 components).
Normalize F + v* by sqrt(2 T/dt), where v* = v − dt F/2 except at setup (v).
For M components require mean and adjacent correlation within 5/sqrt(M)
of zero and second moment within 5 sqrt(2/M) of one. Compare independent
engine moments with these bounds multiplied by sqrt(2).

For every seed and schedule, compare the tag-ordered positions, velocities
and forces after each chunk of the 3 + 4 + 5 run with independent runs from
step zero to steps 3, 7 and 12. Require 1e-9 relative agreement within a
backend (1e-12 absolute for zero references). Changing only one force at
step 3 or 7 must fail even when the final checkpoint agrees.

## Timing

Run each client with `time` for both schedules. The periodic liquid has
36³ atoms at reduced density 0.8, LJ cutoff 2.5 and skin 0.3. Adjacent
oppositely charged atoms form harmonic dimers at the initial lattice
spacing. With a constant field and Langevin temperature 1, discard 300
warmup steps and measure 100 outer steps at dt 0.004.

## Placement control

In a private build, overriding only the resolved force level of
`fix_langevin` to level zero (innermost) left the no-fix and field-only
checks intact. For schedule [4] with drag alone the first production step
failed on the first atom's x coordinate (6.00054472 Å versus the LAMMPS
pin 6.000544961607421 Å). The normal client uses the schedule unchanged.

## Per-kick replay

A separate run for seed 23456 samples every completed outer step from
0 through 12. For unit masses and damping 1 the final half-kick adds
0.002 F to velocity. Subtract it before adding velocity back to F to remove
drag, except at setup where there is no kick. The checker requires exact
equality of these tag-ordered noise vectors across [4] and [2, 3] within
each backend, distinct vectors at all 13 steps, and exact force and
velocity agreement with the four overlapping checkpoints above.
To detect reuse under a changing temperature, divide each kick by
sqrt(2 T/dt) and require the absolute correlation of every pair of steps
within each schedule to be at most 5/sqrt(12288).

The FixLangevin component tests isolate counter selection from integration.
At completed step N, re-preparation and the preceding production launch
must reproduce the same tagged single launch at N − 1, including the
distinct setup draw at −1. CUDA production uses the device step even
when the captured host step is stale. At the zero-temperature endpoint
the CPU drag is checked analytically and the device result must equal
that drag encoded and decoded in the active force representation.

The real PPPM/CHARMM deck in `compare_lammps_units` checks eligibility
per component. A lone Langevin thermostat must run. A post-force
`FixAddForce` immediately before or after it must still be refused.
For the original no-hook control, remove only the CPU `FixLangevin`
override of `supports_respa()` in a private build. The same lone thermostat
must then throw `std::invalid_argument` identifying `fix_langevin` and
`run_style respa` before integration.
