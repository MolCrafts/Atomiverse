# Free Cartesian saddle search

Run from the repository root with a PATH-enabled installation.

```sh
python tools/openmm_oracle/pin_fr_cg.py tools/openmm_oracle/inputs/ef_ts.json
python regressions/path/ef-ts/replay.py
```

[OpenMM Reference 8.6.1.dev-b399af4 output](openmm.jsonl) pins prescribed
energies and physical forces. The pin uses one CustomExternalForce and Context
per surface, Context.setPositions and Context.getState with energy and forces.
OpenMM uses nm and kJ/mol, so the expression converts coordinates by 10
and energies by 96.48533212331002 kJ/mol per eV. The replay uses metal units
(Å, eV, eV/Å, eV/Å²). Compare each nonzero reference to relative tolerance
1e−9 and each exact zero to absolute tolerance 1e−12. Compare unit modes
up to a global sign. Use a 1e−13 eV/Å search tolerance and count eigenvalues
below −1e−8 eV/Å².

## Independent stationary points

OpenMM's LocalEnergyMinimizer minimizes energy. The search oracle is instead
the closed-form stationary point and spectrum of each smooth polynomial.
There is no reference search runtime.

- For the [signed and coupled quadratics](../saddle-search/REFERENCE.md)
  write V = RᵀR − 2(uᵀR)² with u = (0,1,0) or (1,0,0,2,0,0)/√5.
  The gradient is 2R − 4u(uᵀR) and the Hessian has eigenvalue −2 along u
  and +2 on its orthogonal complement. The unique stationary point is zero.
- V = (x²−1)² + y² + 1.5z² has gradient (4x(x²−1),2y,3z)
  and Hessian diag(12x²−4,2,3). The origin is the saddle of energy 1
  with spectrum (−4,2,3). At (±1,0,0) the energy is 0 and the spectrum
  is (2,3,8). Both minima must fail certification. With y fixed at 0.2,
  the free saddle has x = z = 0, energy 1.04 and reaction force −0.4 along y.
  Every probe must respect that anchor.
- The positive and index-two controls have Hessians diag(2,2,2) and
  diag(−2,−2,2). Neither origin may pass, despite zero force.

## Algorithm and controls

The search needs the full free Cartesian Hessian to count unstable directions.
With g = −F, difference g centrally along each free axis and combine
each pair of estimates before symmetrization. For stored distances a to the left
and b to the right, weight the forward and backward slopes by a and b respectively
and divide by a+b. Extrapolate linearly to ab = 0 using the two distinct
positive products. This reduces to (4D(h/2) − D(h))/3 for exact probes and cancels the quadratic error
exactly for cubic forces. For d free coordinates each accepted point costs
4d force probes, O(d²) storage and an O(d³) symmetric eigensolve H = UΛUᵀ.
The last point is always evaluated, even on budget exit.

Choose the initial eigenvector by ascending ordinal. Project the previous
accepted direction onto the eigenspace with largest projection norm and
normalize it. This aligns signs and handles basis rotations at repeated roots.
In modal coordinates b = Uᵀg, reflect −b along the tracked unit vector v.
Divide component i of 2v(vᵀb) − b by max(|λᵢ|, curvature_tol) + μ.
This gives a climbing step along v and downhill steps elsewhere, matching
Newton locally at the intended saddle. Choose the smallest nonnegative μ
that bounds the norm by the radius using bisection. Transform back with U.

Reject when ‖g_trial − g − Hs‖ exceeds half the larger of ‖g‖ and ‖Hs‖.
Halve the radius and reuse the accepted model for up to 24 attempts.
Double the radius within its cap for errors below 10% at ≥95% of the bound.
Convergence requires a small free gradient, index one and a negative tracked
curvature beyond the threshold.

At x = 0.8 the x curvature is 3.68, initially ordinal 2. Following that
ordinal without overlap tracking loses the x mode after the crossing.
At x = 0.55 a radius of 1 must cause rejection before recovery. Reversing
the climbing term in the modal numerator must fail both the modal-step unit
test and the displaced signed search.
