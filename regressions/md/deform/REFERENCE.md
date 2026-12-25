# Uniaxial affine remap

The external reference is single-rank LAMMPS 22 Jul 2025 (20250722).
Run these commands from the repository root in the respective LAMMPS and
Atomiverse Python environments.

~~~sh
python -B tools/lammps_oracle/pin_deform.py > regressions/md/deform/lammps.jsonl
python -B regressions/md/deform/uniaxial.py --cuda
~~~

Omit `--cuda` for a CPU-only replay. With it, each record includes both
backends, their errors against LAMMPS and CUDA errors against CPU.

The deck is `tools/lammps_oracle/inputs/deform/in.uniaxial`. Each JSON line
records one final sample in reduced LJ units. Lines 1–6 use engineering
strain and 7–12 true strain. Each group contains x, y, z in order, with
compression then tension. Positions and forces are xyz triples in ID order.
The configurational virial is `compute pressure NULL virial` times volume
divided by nktv2p, ordered xx, yy, zz, xy, xz, yz. Energy is the total
shifted pair potential with thermo normalization off.

## Geometry

In LAMMPS stable_22Jul2025, `src/fix_deform.cpp` methods
`FixDeform::init`, `end_of_step` and `apply_strain` give
L/L₀ = 1 + Rt for erate and
L/L₀ = exp(Rt) for trate, with t = n dt. The bounds move about their
midpoint. `update_domain` uses `Domain::x2lamda` and `lamda2x` in
`src/domain.cpp` to preserve fractional coordinates. Compare positions
after subtracting the final lower bound from each LAMMPS position.

Atomiverse multiplies the selected row of H (lattice vectors in columns)
and the corresponding Cartesian coordinate by Ltarget/Lcurrent. For this
diagonal transformation D, (DH)⁻¹Dr = H⁻¹r. This costs one scalar update
and one multiply per atom, linear in atom count. To match it, control xy
and xz for x strain and yz for y strain. A tilt h_ab takes engineering
rate R h_ab(0)/L_b(0) or true rate R. Unspecified LAMMPS tilts stay fixed.

On CUDA, one thread reads the device step and live diagonal, stores the
activation step and length on first use, and updates the row and scale.
The next kernel on that stream applies the scale to one position column
in parallel, including position corrections. Graph replay uses the same
device clock. The replay passes 0.03 to `set_deform` so that matching the
LAMMPS timestep of 0.01 requires both backends to adopt the integrator clock.

## Sampling and comparison

LAMMPS deforms at end of step without an integration fix. After removing
the fix, run 0 samples the remapped geometry. Atomiverse deforms after
drift and before forces. For compression the stationary pair crosses the
2.5 cutoff only on step four. Its step-three and step-four distances are
2.51140 and 2.48619 (erate) or 2.51252 and 2.48818 (trate). Only the
final half-kick changes velocities. For stretch the client uses zero
epsilon during remap and evaluates the final frame with unit epsilon.
Both cases use unit sigma, dt = 0.01 and |R| = 1.

The replay checks each of the twelve pins twice. It runs four steps
continuously, then starts fresh and runs one step followed by three on
the same driver and Frame. Both schedules use the same final reference.

Continuous CUDA compression requests a virial every step through
`MD.set_pressure_series`. Compare the configurational stress returned on
the Frame. The temporary pressure series includes kinetic terms and is
discarded. For CUDA continuation and stretch, use `Evaluate.run` on a
copy of the final Frame for the virial alone. CPU stress and both
backends’ energies and forces come from MD. Stretch uses a zero-step
MD run for the final unit-epsilon evaluation.

Require matching IDs, shapes and finite entries. Compare every cell,
position, energy, force and virial component to LAMMPS at relative tolerance
1e-8, with absolute tolerance 1e-12 only for exact zeros. The FP64 backend
comparison uses 1e-9 relative and the same zero criterion. Swapping erate
and trate in the shared binding must fail the cell check.
