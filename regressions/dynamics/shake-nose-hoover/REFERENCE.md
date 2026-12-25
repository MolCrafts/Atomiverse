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

### Independent trajectory check

Start CPU and CUDA from the input deck and let each advance its own state.
Compare all 606 records by case and step, including the six initial states.
In particular, retain array index 6 (tag 2 Fz) of `shake-image/npt/83`.
The FP64 replay gave 8.893708184270696e-05 on CPU and
8.893708184273991e-05 on CUDA, a relative difference of 3.71e-13 or less.
The largest relative differences over all records were 1.11e-15 for
energy, 5.30e-12 for force and 8.77e-15 for virial (rounded up).
These are replay diagnostics. Apply the componentwise tolerance above
to the two current trajectories.

LAMMPS 20250722 supplies the six peak bounds, the initial and NVE
energy and force references, and the image history. Its unconstrained
run-zero replay checks the reaction at each sampled state separately.
That subtraction cannot detect divergence between independent trajectories.
Ignoring periodic images fails the peak check. Disabling both drift
repairs violates the squared-length criterion in both ensembles.

### Identical-frame comparison

This separates force encoding from accumulated trajectory rounding. Take
each of the 404 CPU records of the `shake` and `shake-image` cases as a
fresh initial state on both backends. Restore the three lengths, positions
and velocities in tag order with the same bond, masses and image flags.
Call `MD::run(frame, 0)` and compare the resulting energy, nine forces
and six virials between backends. The setup prediction uses a full-step
velocity, so compare the two setup results to each other. The continuing
trajectory uses a half-step velocity during the force solve.

### Integration order

In LAMMPS stable_22Jul2025, `src/RIGID/fix_shake.cpp` implements
`FixShake::setup`, `post_force`, `unconstrained_update` and `shake`.
The dimer quadratic uses the old bond direction and predicts the next
position from the half-step velocity and force. In `src/fix_nh.cpp`,
`FixNH::final_integrate` and the next `initial_integrate` change velocities
after that prediction. NPT also calls `remap` around `nve_x`. The SHAKE
solver tolerance therefore does not bound this completed-step observable.

Atomiverse first repairs the ordinary Verlet prediction before the
thermostat measures kinetic energy. A second solve after chain scaling,
barostat scaling and the force kick uses the actual drift below. Both
repairs change momentum without tallying the force-level virial again.
Once the impulse changes the physical state, subsequent trajectory
differences from LAMMPS are diagnostics. In addition to the external
peak comparison, check that the completed step satisfies the SHAKE
criterion |r² − d²| / d² ≤ 1e-8 up to coordinate roundoff.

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
linear position pass.

Before committing positions, apply that same linear map to the old
minimum-image bond and the relative kicked velocity. This avoids
subtracting two coordinates rounded at the scale of the periodic box.
Take minimum images in the **next** cell while retaining the
old minimum-image direction for each constraint. For a converged SHAKE
displacement δx, add δx/(hA) to the kicked velocity on that axis.
This changes the upcoming position by exactly δx in real arithmetic.
For a tilted cell with half-remap M, the corresponding map is
M(Mx + hv) and the velocity increment is M⁻¹δx/h. In NVT, A = 1.
There is no further force kick in the prediction. The extra solve
reuses the cluster scratch and costs one pass over constrained endpoints
plus one pass over bonds per iteration. CUDA reads the coefficients and
next cell directly from the integrator's device history.

For an isolated bond with reference vector r and predicted increment u,
the first quadratic trial can use u·(2r + u) for the change in squared
length. This equals |r + u|² − d² when |r| = d. It retains the small
radial displacement before rounding at coordinate scale. Use the
expansion only when it agrees with the direct residual to roundoff,
4εd(d + Lx + Ly + Lz), allowing for both endpoints and the derivative
of the squared length. A different image or an initially stretched bond
can invalidate the expansion. The trial never decides convergence.
Every iteration checks the full minimum-image squared length against
the specified tolerance. Later trials use its residual directly.
