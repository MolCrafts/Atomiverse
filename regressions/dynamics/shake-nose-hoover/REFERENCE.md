# SHAKE bond drift under Nosé–Hoover integration

## External reference

Run `python -B tools/lammps_oracle/pin_shake.py --nh` from the repository
root with single-rank LAMMPS 22 July 2025 (20250722). The script fills
`tools/lammps_oracle/inputs/shake/in.dimer` for the [oblique dimer and
periodic translation](../shake-csvr/REFERENCE.md). SHAKE precedes the
integrator so the pressure calculation includes its virial. The bond
crosses the x face in the translated case. Atom 2 has x image +1.

In reduced LJ units the step is 0.1 and SHAKE uses tolerance 1e-8 and
500 iterations. Both ensembles use T = 0.01, damping time 10, three chain
links, one subcycle and zero drag. NPT adds isotropic P = 0, damping time
100, a three-link pressure chain, one pressure subcycle, MTK and dilation
about the origin. The thermal degree count is 9 − 3 − 1 = 5. Check it
with twice the kinetic energy divided by the reported temperature.

After run zero, continue 100 times with `run 1 pre no post no`. At each
step take the tag 2 minus tag 1 displacement and reduce each component
modulo the **current** cell length to its nearest image. The residual is
the absolute difference between its Euclidean norm and 1.09. All four
initial residuals are zero. The following pin output gives the maximum
over steps 1–100 and the first step attaining it.

```jsonl
{"version": 20250722, "shake/nvt/max": [1.0342756984194068e-07, 100]}
{"version": 20250722, "shake/npt/max": [2.7497294039502407e-06, 44]}
{"version": 20250722, "shake-image/nvt/max": [1.0342757139625292e-07, 100]}
{"version": 20250722, "shake-image/npt/max": [2.7497294050604637e-06, 44]}
```

## Replay and interpretation

Compile [the shared client](../shake-csvr/client.cpp) as C++20 or CUDA
C++20 against Atomiverse. Run `shake_client cpu nh` and
`shake_client cuda nh` in FP64. Each case reuses one public MD driver
and Frame. Compare the last record with `nh-continuous`, which runs 100
steps in one call. Each array contains potential energy, nine force and
nine position components in tag order, six configurational virials
(xx, yy, zz, xy, xz, yz), nine velocity components and three box lengths.
LAMMPS virials are the pressure tensor without kinetic terms multiplied
by volume divided by nktv2p.

Compare each peak independently. Smaller passes. Allow 1e-8 relative
plus 256 machine epsilons times 25 for coordinate subtraction and
periodic wrapping. Compare energy and each force at initialization and
in the separate NVE replay to LAMMPS at 1e-8 relative. For every sampled
step compare FP64 energy, forces and virials componentwise at 1e-9
relative between backends. Report raw relative errors separately for
near-zero components. The absolute roundoff scale for a cancelling
constraint force is one coordinate spacing at 24 divided by the squared
step and the inverse-mass sum, about 3.3e-13. A virial carries another
factor of the bond length.

In LAMMPS stable_22Jul2025, `src/RIGID/fix_shake.cpp` implements
`FixShake::setup`, `post_force`, `unconstrained_update` and `shake`.
The dimer quadratic uses the old bond direction and predicts the next
position from the half-step velocity and force. In `src/fix_nh.cpp`,
`FixNH::final_integrate` and the next `initial_integrate` change velocities
after that prediction. NPT also calls `remap` around `nve_x`. The SHAKE
solver tolerance therefore does not bound this completed-step observable.

Atomiverse rechecks the prediction before the next integrator call and
can apply an extra momentum impulse without an extra virial tally.
Nosé–Hoover scaling still follows that check. Once the impulse changes
the physical state, subsequent trajectory differences from LAMMPS are
diagnostics. The acceptance criterion is the peak constrained-length error.

The CPU atom chain reads kinetic energy from the velocities after the
pre-drift impulse. On CUDA, the outer thermostat step reduces the same
sum of mass times squared speed with the existing CUB block reduction.
The initial chain kernel multiplies by half the kinetic unit conversion
and clears the four reduction slots before NPT accumulates the scaled
pressure tensor. This costs one linear pass over the atoms and keeps the
chain state and scratch on device. NPH has no atom chain.

For a diagonal barostat, write the two half-remaps around translation as
\(A(Ax + hv) = x + [x\,\mathrm{expm1}(h\dot\omega) + vhA]\), where
\(A = \exp(h\dot\omega/2)\). Combining both increments before adding
the coordinate avoids a second rounding at box scale. The fixed-cell
drift uses one fused multiply-add. SHAKE similarly computes the velocity
and force displacement together before adding the coordinate. Rounding
there matters because the reaction divides the predicted displacement
by a factor proportional to the squared timestep. Both calculations
remain linear in the number of updated atoms.

For an identical-frame comparison, use each of the 404 CPU records as
a fresh initial state on both backends. Restore the three lengths, positions
and velocities in tag order with the same bond, masses and image flags.
Call `MD::run(frame, 0)` and compare the resulting energy, nine forces
and six virials between backends. The setup prediction uses a full-step
velocity, so compare the two setup results to each other. The continuing
trajectory uses a half-step velocity during the force solve.
