# Physical-mass RPMD

Run `python pin_openmm.py inputs.json > oracle.jsonl` with OpenMM 8.6.1
Reference. No thermostat, contractions, constraints or COM removal.
The numerical LJ length, time, mass and energy units here are nm, ps, Da
and kJ/mol. Match the spring frequency with reduced T = omega_per_bead_ps / (2π).
OpenMM's effective constant is resolved independently by getTotalEnergy()
on two stationary copies of one dalton separated by one nm at 300 K.
Both cyclic links count, so the printed 6170.450890258793 kJ/mol equals
(2 omega_per_bead_ps)². Use k = 2K in HarmonicBondForce.

Require 1e-9 relative for nonzero states and energies at matching dt,
1e-12 absolute for exact zeros. Compare trajectories in max norm per field.
For second-order splitting, coarse error against the quarter step must be
within 4/3 times the coarse to half-step difference plus numerical resolution
(1e-9 times peak magnitude). Require successive differences and peak absolute
Hamiltonian drift to shrink by a factor between 3.8 and 4.2 under halving.

Run `python check_rpmd.py` with the matching Atomiverse extension. The
analytic deck in `analytic()` superposes the centroid and first cyclic
wave for two different masses. Its free forces vanish identically because
there is no physical potential. Only exact zeros use the absolute bound.
The wrong-mass control divides propagation masses by P while leaving the
initial velocities, physical springs and reported Hamiltonian unchanged.
This multiplies internal frequencies by √P and must fail the free P=2
coordinate comparison. The independent estimator replays are
`python ../pimd/check_harmonic.py` and `python ../pimd/check_pile.py`.

## Propagation

The comparison follows OpenMM 8.6.1
`plugins/rpmd/openmmapi/src/RPMDIntegrator.cpp` (step, getState,
getTotalEnergy) and `plugins/rpmd/platforms/reference/src/ReferenceRpmdKernels.cpp`
(ReferenceIntegrateRPMDStepKernel::execute and computeForces).
For each bead b the energy is the physical potential plus
M (|v_b|² + Ω² |q_b − q_{b−1}|²)/2 per atom, with M = m mvv2e
and Ω = P kBT/ℏ. Sum all P links, including both directions at P = 2.

Each bond kick adds dt F/(2M), once before and once after the rotation.
The final physical forces are reused. The free rotation diagonalizes in
the orthonormal cyclic basis B at frequencies w_j = 2Ω sin(πj/P).
For each mode the two rows of the propagator are
(cos wt, sin(wt)/w) and (−w sin wt, cos wt), with sin(wt)/w = t at zero.
For a pure trap replace w² by w² + K/M and rotate over the entire elapsed
time. The combined propagator is circulant because the spring matrix
commutes with cyclic shifts. For each rotation entry R, precompute
C_b = Σ_j B_0j R_j B_bj and use C_((b−s) mod P) from input b to output s.
This uses O(NP) storage and O(NP²) arithmetic per rotation. All Cartesian
components share the same coefficients. Bond splitting is symmetric
with global error O(dt²). Only the free and pure trap rotations are exact.

## Periodic Lennard-Jones production

Regenerate the second pin with
`python pin_openmm.py periodic.json > periodic.jsonl`. The same checker,
thresholds and timestep refinement apply to the unshifted 12-6 potential.
OpenMM Reference uses CutoffPeriodic with zero charges and no dispersion
correction. Two atoms interact across the cell boundary. Each bead uses
a separate neighbor list for the physical kicks. The evaluation copy may
wrap at a rebuild while the spring rotation keeps continuous coordinates.

From the repository root run `python benchmarks/compare/rpmd/compare.py`.
Set `ORACLE` to the OpenMM Python executable if it differs. The benchmark
shares one liquid snapshot at reduced density 0.8 between the two engines,
adds the same seeded bead perturbations and disables the thermostat for
production. Each engine advances 2 warmup steps followed by five alternating
10-step intervals on 2,048 atoms and 32 copies. The OpenMM CPU platform
provides timings. The double-precision Reference platform supplies the pins.

### Image and tag replay

Run `python pin_openmm.py crossing.json > crossing.jsonl` with OpenMM
8.6.1 Reference (full build string on each record). The input coordinates
are continuous. At steps 0, 1, 2 and 10 compare three unequal masses on
three and four copies, reversing odd rows and wrapping every copy on
import. Repeat with explicit images and with inferred links. The checker
reconstructs q from output positions and images and uses the same 1e-9
component bounds as above for q, v, F, potential, kinetic, spring and total.
The pin obtains spring energy by subtracting the sum of copy kinetic and
potential energies from getTotalEnergy(). Physical LJ uses the periodic
cutoff in ReferenceCalcNonbondedForceKernel::execute. Orthorhombic nearest
links reduce each coordinate by the nearest multiple of its box length
in O(NP) work. Explicit offsets bypass this reduction. Reordering by tag
precedes lifting so each cyclic link connects the same atom.
