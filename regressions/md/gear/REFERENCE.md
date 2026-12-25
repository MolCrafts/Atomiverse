# Gear trajectories in reduced LJ units

Compile `trajectory.cpp` as a C++20 client linked to `atomiverse`. For the
CUDA client compile the same source as CUDA C++20 with `GEAR_CUDA` defined
and separable compilation enabled. Save the JSON lines starting with
`{` from each executable (disable logging). Run `python check.py cpu.jsonl`
and `python check.py gpu.jsonl cpu.jsonl` here with NumPy installed.

## External observations

From the repository root, `python tools/lammps_oracle/pin_gear.py` prints
the lines archived in `lammps.jsonl`, keyed by case, step and phase. Each
line contains LAMMPS 22 Jul 2025 (20250722) global potential energy,
forces by ascending ID and the six interaction virials xx yy zz xy xz yz.
The same ID is one plus the Frame tag. The additional internal force array
is a field-free replay for configurational feedback.

Inputs live in `tools/lammps_oracle/inputs/gear/`. Each snapshot resets
the periodic 9³ box with `in.snapshot`. Odd and even IDs have masses 1
and 2 and charges 0.8 and −0.7. The eight-species Flow boundary uses
eight distinct Frame types. The zero pair potential in that case is
independent of type, so the deck needs only two masses. `in.born` defines
the shifted pair table, `in.field` adds the uniform drive and `in.measure`
requests total energy and kinetic-free pressure at run zero. All Born
contacts remain inside the cutoff of 3 and within one minimum image.
The field-only case crosses the x face and uses the positive x image.

The stable_22Jul2025 sources are `src/pair_born.cpp`
(`PairBorn::init_one`, `compute`), `src/fix_efield.cpp`
(`FixEfield::post_force`) and `src/compute_pressure.cpp`
(`ComputePressure::compute_vector`, `virial_compute`). For separation r,
B = A exp((σ−r)/ρ), U = B − C/r⁶ + D₈/r⁸ minus its cutoff value.
The pair force is −U′ times the unit separation. Pressure times volume
divided by nktv2p gives the sum of separation ⊗ pair force. The field
adds qE and −qE·r_unwrapped with no virial.

The initial coordinates and corrected Frame coordinates at steps 1–6
and 40 are replay inputs. The negative-Laplacian case also pins the
step 9 predictor. The Born and field forces nearly cancel along y for
tag 1 (LAMMPS ID 2), leaving a total of 5.8142938140742784e−5.
This tests FP64 force resolution before Gear corrects the velocity.

An observer records predicted positions and velocities by tag at
`post_force`, before correction. On CUDA it gathers the eight or fewer
rows on device and reads them only at retrieval. The five-sample
extrapolation below checks those observations. Only LAMMPS supplies the
external observations. MD returns predicted-state forces with corrected
positions and velocities. A separate Evaluate on a copy supplies each
corrected-state observation. LAMMPS FixNH integrates different equations.

## Analytic and literature checks

At h = 0.001, field-only motion obeys v = v₀ + qEt/m and
r = r₀ + v₀t + qEt²/(2m) using Frame images to unwrap the trajectory. The other cases check local
identities using public states and rates, with LAMMPS forces at pinned
steps and measured forces between them.

For each variable, integrate the quartic through rates at 0,−1,…,−4
over [0,1] for the predictor (Adams–Bashforth). Extend missing past
rates as constants except for position, whose initial slope is
a_eff + ξ̇ F_U. This gives the initial quadratic position kick.
Adding the measured endpoint derivative changes the integral by
the derivative residual times the integral of
s(s+1)(s+2)(s+3)(s+4)/120, or 95/288. Thus the value is the integral
of the six-sample quintic (Adams–Moulton). The derivative history
retains the latest five samples. The four-factor endpoint basis for that
history integrates to 251/720 and cannot give the value correction.
See C. W. Gear, *Numerical Initial Value Problems in Ordinary Differential
Equations* (1971). The check costs O(N) per step for fixed history length.

J. Petravic and J. Delhommelle, JCP **118**, 7477 (2003), eqs. 9–11,
give the Gaussian constraint geometries. Subtract mass-weighted means
from v to get w. Flow subtracts species means along the chosen axis,
Transverse zeros that component. The respective Kinetic, Flow and
Transverse degrees of freedom are 3N−3, 3N−2−S and 2N−2.
Differentiating constrained kinetic energy gives Σm w·(a−αw) = 0.
Scale only w to Σm w² = 0.04 dof at startup and after correction,
retaining the derivative samples. Drift is the absolute fractional
deviation before projection.

C. Braga and K. P. Travis, JCP **123**, 134101 (2005), give
ṙ = v + ξ F_U, v̇ = F_total/m and ξ̇ = (Σ|F_U|² − T₀ D)/20.
T₀ is 4 in the hot case and 0.04 otherwise. The radial trace
D = 2 Σ(U″+2U′/r) counts both partners. Each summand before doubling is
B(ρ⁻²−2/(ρr)) − 30C/r⁸ + 56D₈/r¹⁰. This constant-size analytic
check includes a negative D and both signs of feedback.
The reported instantaneous temperature is Σ|F_U|²/D. The field enters
only the acceleration. This short trajectory does not test equilibrium.

## FP64 acceptance

Apply 1e−8 relative to each external energy, force and virial component,
1e−9 relative to CPU observables, positions and velocities, and 1e−12 absolute to exact zeros in
these reduced units. Require constrained temperature within 1e−12
relative, orthogonality, excluded modes, drift and ballistic errors
within 1e−12 absolute on this fixture. Local integration identities and diagnostic
errors have a 1e−10 absolute bound since diagnostics can approach zero. Require finite complete records,
including fresh uninterrupted 40-step runs for all 16 cases. These start
with the opposite row order from the repeated one-step runs. Compare by
tag after step 40, including the final pre-correction positions and
velocities at `post_force` and the field-only periodic crossing. The client
also requires rejection of zero peculiar kinetic energy.
