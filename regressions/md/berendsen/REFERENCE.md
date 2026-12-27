# Isotropic pressure relaxation

LAMMPS stable_22Jul2025 (Python version 20250722) produced the raw
[lammps.jsonl](lammps.jsonl) records with
[the input deck](../../../tools/lammps_oracle/inputs/berendsen/in.iso).
Run from the repository root with the corresponding Python packages installed.

```sh
python tools/lammps_oracle/pin_berendsen.py > regressions/md/berendsen/lammps.jsonl
python regressions/md/berendsen/replay.py
OMP_NUM_THREADS=1 python benchmarks/compare/berendsen/compare.py
```

The two atoms have equal masses and opposite velocities. In reduced units
the targets −1 and +1 bracket the initial pressure. A metal case exercises
bar conversion. The stationary pair is outside the cutoff at zero pressure.
Each history starts at setup and takes eight single steps without repeating
setup. The pin also requires an uninterrupted LAMMPS run to give the same
endpoint. The replay checks every step, splits of 2, 1 and 5, and one call
of eight steps. Doubling the contraction modulus must fail on the first box.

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

The timing client melts a 25 × 25 × 20 FCC lattice (50,000 atoms) at reduced
density 0.8442. Both programs start with the same orthorhombic box,
positions and velocities.
It alternates five pairs of single-thread runs with 20 warmup and
100 measured steps each, comparing final volumes as well.
