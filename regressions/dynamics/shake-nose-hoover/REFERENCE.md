# SHAKE bond drift under Nosé–Hoover integration

## External reference

Run `python -B tools/lammps_oracle/pin_shake.py --nh` from the repository
root with single-rank LAMMPS 22 July 2025 (20250722). The script fills
`tools/lammps_oracle/inputs/shake/in.dimer` for the [oblique dimer and
periodic translation](../shake-csvr/REFERENCE.md). SHAKE precedes the
integrator so the pressure calculation includes its virial. The bond
crosses the x face in the translated case. Atom 2 has x image +1.
For `shake-cross`, translate the periodic case another 0.45 along x to
(23.95, 0.822, 3.75). LAMMPS 20250722 changes the x image of tag 1
from 0 to +1 at step 42 in both ensembles. Tag 2 stays at +1.

In reduced LJ units the step is 0.1 and SHAKE uses tolerance 1e-8 and
500 iterations. Both ensembles use T = 0.01, damping time 10, three chain
links, one subcycle and zero drag. NPT adds isotropic P = 0, damping time
100, a three-link pressure chain, one pressure subcycle, MTK and dilation
about the origin. The thermal degree count is 9 − 3 − 1 = 5. Check it
with twice the kinetic energy divided by the reported temperature.

After run zero, continue 100 times with `run 1 pre no post no`. At each
step take the tag 2 minus tag 1 displacement and reduce each component
modulo the **current** cell length to its nearest image. The residual is
the absolute difference between its Euclidean norm and 1.09. All six
initial residuals are zero. The following pin output gives the maximum
over steps 1–100 and the first step attaining it.

```jsonl
{"version": 20250722, "shake/nvt/max": [1.0342756984194068e-07, 100]}
{"version": 20250722, "shake/npt/max": [2.7497294039502407e-06, 44]}
{"version": 20250722, "shake-image/nvt/max": [1.0342757139625292e-07, 100]}
{"version": 20250722, "shake-image/npt/max": [2.7497294050604637e-06, 44]}
{"version": 20250722, "shake-cross/nvt/max": [1.0342756984194068e-07, 100]}
{"version": 20250722, "shake-cross/npt/max": [2.7497294035061515e-06, 44]}
```

## Replay and interpretation

Compile [the shared client](../shake-csvr/client.cpp) as C++20 or CUDA
C++20 against Atomiverse. Run `shake_client cpu nh` and
`shake_client cuda nh` in FP64. Each case reuses one public MD driver
and Frame. Compare the last record with `nh-continuous`, which runs 100
steps in one call. Each array contains potential energy, nine force and
nine position components in tag order, six configurational virials
(xx, yy, zz, xy, xz, yz), nine velocity components and three box lengths.
The separate `images` array lists xyz image triples in tag order. Check
that each unwrapped position x + H·image changes continuously through
the crossing (less than 0.03 per component per step for this input).
LAMMPS virials are the pressure tensor without kinetic terms multiplied
by volume divided by nktv2p.

To isolate the reaction at each sample, remove `fix constraint` from
the deck, use `fix integrate all nve`, set the box to the sampled lengths,
scatter the sampled coordinates in tag order and issue `run 0`. Subtract
these LJ forces and virials from the corresponding constrained sample.
The forces on tags 1 and 2 must cancel and tag 3 must have no reaction.
For r the minimum-image displacement of tag 1 from tag 2, check the six
virial differences against r ⊗ F₁ using the reaction on tag 1. Subtracting
two independently integrated trajectories would also measure LJ drift.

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

For a Cartesian axis under diagonal dilation, let h be the timestep,
u = h·ω̇ the strain increment, A = exp(u/2) and v the kicked velocity.
The two LAMMPS half-remaps around the translation give
A(Ax + hv) = x + [x·expm1(u) + v·(hA)]. Evaluating the bracket before
adding x avoids rounding at the coordinate scale after each half-remap.
That rounding matters because the next SHAKE reaction divides a displacement
by h². The same fractional change expm1(u) scales the cell and periodic
ghosts. At zero strain a single fused multiply-add computes x + hv.
The coefficients are computed once per axis. This uses the existing
linear position pass and leaves the chain and impulse ordering unchanged.
