# Stationary L-BFGS origin

From the repository root, run the independent closed form and the public
Python example (the latter needs Atomiverse and molpy).

```sh
python3 -B regressions/minimizer/lbfgs-stationary-roundoff/pin.py
python3 -B regressions/minimizer/lbfgs-stationary-roundoff/replay.py
python3 -B regressions/minimizer/lbfgs-stationary-roundoff/replay.py --device cuda
```

The input in `replay.py` places a bonded pair at (5,5,5) and (6,5,5) Å in
a 20 Å cube. In metal units take harmonic coefficient K = 57/200 eV/Å²,
rest length 2 Å, full bonded LJ weight, well depth 1 eV, σ = (19/40)^(1/6) Å
and cutoff 1.5 Å. For r in Å below the cutoff, x = (19/40)/r⁶ and
xc = 152/3645 at cutoff. The shifted energy and derivatives are

- U = K(r−2)² + 4(x²−x−xc²+xc) eV
- U′ = 2K(r−2) + 24x(1−2x)/r eV/Å
- U″ = 2K + 24x(26x−7)/r² eV/Å²

At r = 1 Å the two slopes are −0.57 and +0.57 eV/Å. Both Cartesian
forces vanish and positive radial curvature gives a local minimum.
`pin.py` evaluates the rational expressions exactly and rounds once for display.

```json
{"python": "3.12.3", "energy_eV": "-0.55265203945499124079625019522392890273802736333855", "slope_eV_A": 0.0, "curvature_eV_A2": 61.56}
```

Require unchanged coordinates, energy within 1e−12 eV, each finite force
component within 1e−9 eV/Å and `force_converged` after two measurements.
The criterion uses 1e−9 for both force and both displacement limits and
1e−13 eV for the energy change.

With no curvature pairs, p = −g. The predicted unit-step drop −g·p must
fit within 4ε|U|, the projected Wolfe energy resolution. A separate component
cap guards against large constant energy offsets. At r = 1 the LJ slope
has sensitivity |24(1−4x)| = 21.6 to x. Allowing ten double epsilons of
relative error in x from forming σ and its powers gives about 103ε in
the slope. Rounding up to 128ε leaves room for the final arithmetic.
This is a conservative scale for this cancellation, not a force tolerance.
The guard uses the global slope and maximum component already available,
so it costs constant work and no extra reductions. The ordinary force phase
remeasures the unchanged origin. Only the criterion can declare convergence.

The CUDA replay runs fresh CPU and FP64 CUDA frames. The configurational
virial vanishes because the pair forces cancel along the bond. Require
each stress entry within 1e−9 eV of zero and compare energy, forces and
stress to the CPU at 1e−9 relative with no absolute allowance. The scalar
FP64 LJ force evaluates 2x²−x with one fused multiply-add so rounding the
energy product separately cannot change the residual against the spring.

The CPU search uses strong Wolfe. The CUDA Armijo origin check reads the
history count, reduced direction maximum, slope and energy on device.
A held step restores coordinates and images and disables trial forces.
Submission starts with one iteration and doubles to 32, with at most
two chunks outstanding. The criterion still sees each accepted measurement.

For the control, increasing K by δ = 1e−5 eV/Å² changes U′(1) by −2δ.
A zero-step evaluation must return x forces (−2δ, +2δ) and zero transverse
forces. One step must increase the separation, violating the stationary
coordinate check. Disabling the roundoff guard instead exhausts Armijo
at the unperturbed origin.
