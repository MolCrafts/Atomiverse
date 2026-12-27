# Isotropic pressure relaxation

LAMMPS stable_22Jul2025 (Python version 20250722) produced the raw
[lammps.jsonl](lammps.jsonl) records with
[the input deck](../../../tools/lammps_oracle/inputs/berendsen/in.iso).
Run from the repository root with the corresponding Python packages installed.

```sh
python tools/lammps_oracle/pin_berendsen.py > lammps-check.jsonl
cmp lammps-check.jsonl regressions/md/berendsen/lammps.jsonl
python regressions/md/berendsen/replay.py
python regressions/md/berendsen/replay.py --device cuda
```

The two atoms have equal masses and opposite velocities. In reduced units
the targets −1 and +1 bracket the initial pressure. A metal case exercises
bar conversion. The stationary pair is outside the cutoff at zero pressure.
Each history starts at setup and takes eight single steps without repeating
setup. The pin also requires an uninterrupted LAMMPS run to give the same
endpoint. The replay checks every step, splits of 2, 1 and 5, and one call
of eight steps. Doubling the contraction modulus must fail on the first box.

The default replay uses CPU. With an FP64 CUDA build, `--device cuda`
first checks CPU and then runs the same public `MD.run(frame, count)`
calls on CUDA. Each partition starts fresh and keeps its driver and Frame
between calls. The comparison covers isotropic relaxation in orthorhombic
cells with VelocityVerlet and shifted LJ interactions. Berendsen coupling
suppresses volume fluctuations, so use it for relaxation only. Lines beginning with `{` contain JSON observations in tag order
or the negative control verdict. The replay checks each split and whole-run
boundary against the corresponding single-step result. These checks and
CPU/CUDA comparisons include every component of both stress tensors and
use 1e-9 relative tolerance with zero absolute tolerance. Nonfinite results
fail. LAMMPS supplies scalar pressure rather than separate stress tensors.

To check sensitivity to an error shared by both backends, replace
`cbrt(volume_factor)` with `sqrt(volume_factor)` in
`include/atomiverse/core/dynamics_math.h` in a scratch copy, rebuild the
extension and run the unchanged CPU replay. It must reject
`expand step 1 lengths` before any cross-device comparison.

## Which pressure and force?

In LAMMPS src/verlet.cpp, Verlet::run finishes the velocity kick before
FixPressBerendsen::end_of_step in src/fix_press_berendsen.cpp.
ComputeTemp::compute_scalar and ComputePressure::compute_scalar
combine kinetic energy and virial. A separate `fix ave/time`, registered
before the barostat, captures that pressure at the **old** volume.
The isotropic coupling uses one pressure on all axes and remap moves both
bounds. The stored forces and potential energy belong to the force evaluation
before remapping. A second `run 0` would replace them.

Atomiverse reuses the two stress sums and multiplies each coordinate by
the same factor as the box edges. Subtracting the new LAMMPS lower bound
cancels the midpoint translation, so this linear pass preserves fractional
coordinates. With the old volume V, the pressure and length factor satisfy

    P = nktv2p (2 KE + trace(W)) / (3 V)
    μ³ = 1 + dt (P − target) / (Pdamp K)

None of these cases reaches the Atomiverse safety clamp. In metal units
the replay scales the input mass by LAMMPS mvv2e divided by the exact-SI
conversion, matching both acceleration and kinetic energy. It scales
target and modulus by 1602176.634 / 1602176.5 and reports pressure in
LAMMPS bar using the recorded nktv2p. Every nonzero energy, pressure,
edge, coordinate, velocity and force component must agree to 1e-8
relative with zero absolute tolerance. Tags, zeros and stationary
Atomiverse coordinates and edges are exact.

## Matched liquid runs

```sh
export OMP_NUM_THREADS=1
python benchmarks/compare/berendsen/compare.py --save liquid.npz
python benchmarks/compare/berendsen/compare.py --device cuda --load liquid.npz
```

The timing client melts a 25 × 25 × 20 FCC lattice (50,000 atoms) at reduced
density 0.8442. Both programs start with the same orthorhombic box,
positions and velocities.
It alternates five pairs of single-thread runs with 20 warmup and
100 measured steps each, comparing final volumes as well.

The first command alternates CPU and LAMMPS. The second alternates CUDA
and CPU using the saved positions, velocities, cell and reference final
volume without importing LAMMPS. Final volumes must match LAMMPS within
1e-8 relative and CUDA must match CPU within 1e-9 relative. Both checks
use zero absolute tolerance. Add `--profile` to the second
command for a single CUDA run without CPU timing.
