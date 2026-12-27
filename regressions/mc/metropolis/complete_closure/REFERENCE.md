# Uniform closure proposals

## Analytic reference

Use the constrained density and Hastings rule derived in
[local closure](../local_closure/REFERENCE.md). For a symmetric driver
rotation and a fixed path, a state has mass proportional to
`w = exp(-βU)/D`. Uniform selection contributes `1/Nf` forward and
`1/Nr` backward. The directed proposal correction is therefore
`D_old Nf / (D_new Nr)`. Each directed equilibrium flux is
`min(w_old/Nf, w_new/Nr) / sum(w)`. Subtracting the outgoing fluxes
from the stationary mass gives the diagonal flux.

[pin.py](pin.py) generated [pins.jsonl](pins.jsonl) with Python 3.12.16
and SymPy 1.14.0. Each line gives the rational Cartesian input and both
sets of endpoints. Rotate about X by −2 atan(1/8) from side zero, or its
opposite from side one. Only the sign of bead 2's displacement along Z
changes in the driver. Fix the outer pairs for ConRot or constrain the
last two bonds to translate together for parallel rotation.

The pin imposes every one- and two-bond squared distance over the rationals.
It computes a Gröbner basis and reduces powers of a separating linear form
until the first exact linear dependence. This gives a univariate polynomial.
Expressing every coordinate exactly in that power basis verifies that the
projection separates all lifts, including roots sharing bead 3. SymPy isolates
the real roots. Rational interval Horner evaluation bounds each lifted
coordinate to width below 1e-30. The determinant uses the normalized screw
columns including free terminal spin for ConRot and the normalized scalar
triple product for parallel rotation. Both are independent of the production
circle coordinates.

At temperature 1 in LJ units the harmonic energy is Σ 0.75(r−1)². The
asymmetric case instead uses one cosine angle on beads 0, 1 and 3 with
energy 1 + cos θ to exercise unequal energies. The box side is 30 except
in the image case, where it is 2.006. The archived ConRot geometry has
eight and ten roots, reduced to seven and nine by the image restriction.
Parallel rotation has two per side, including the near-tangent pair
separated by 0.0002. The impossible case has no forward solution and the
tangency has a double root with zero determinant.

## Production algorithm

After driving bead 2, intersect pairs of spheres around beads (1,2),
(2,6) and (6,7) to place beads 3, 4 and 5 on circles. Enforce the three
remaining distances between those beads. Each equation is bilinear in
the two circles' sines and cosines. Half-angle substitution gives degree
two in each of its two variables. The coefficient of xyz in
`8(x+y)(y+z)(z+x)` bounds the isolated solutions by 16.

The implementation covers the periodic angle cube directly, including
±π. For half squared distance residual F, the Hessian bound in the
infinity norm is `L = (ri+rj)|ci-cj| + 4 ri rj`, from the two center
terms and the product of the radial vectors. On a cube of radius h,
bound the linear variation by the Jacobian row norm times h and the
remainder by `L h²/2`, inflated for floating point roundoff. Exclude
cubes by those bounds before and after applying the midpoint inverse A.
Where the map `x - A F(x)` maps an enlarged cube strictly inside itself
with derivative norm below one, contract to the enclosed root. Otherwise
subdivide. Merge periodic duplicates only when one root enclosure lies
in the other's uniqueness region. Ambiguous overlap or exhaustion of
100,000 cubes or depth 64 discards the set. Cost is linear in visited
cubes with bounded stack and root storage.

Parallel rotation solves the two fixed dot products in an orthonormal
basis and takes both signs of the remaining normal. Differencing the
old and new in-plane projections preserves small normals near tangency.
This solve costs constant work. Only the selected root translates the
full tail. Both movers validate geometry and count admissible solutions
in both directions before recording one transaction.

## Reproduce

From this directory, with the same C++ standard library as the extension,
run the pin in a SymPy environment and the replay with Atomiverse and molpy.

```sh
python -B pin.py
c++ -O2 -std=c++20 draws.cpp -o "$TMPDIR/draws"
"$TMPDIR/draws" | python -B replay.py
```

Set TMPDIR to a writable scratch directory. The replay conditions seeds
on driver direction, range and root rank, checks every decision and
continues through rejections until every directed endpoint is observed.
The stationary check uses fresh streams conditioned only on direction
and range. It tests each final state within five binomial standard
deviations in 16,384 independent one-step trials for each of the archived
ConRot, parallel and asymmetric cases. This checks the conditional
transition law, without assuming mixing of a continuous trajectory.

Require relative ratio error ≤1e-9, positions and one- and two-bond
distances within 1e-8, energy within 1e-10, exact coordinates and image
flags on rejection and pairwise flux disagreement below 1e-13. Removing
a root, omitting the count factor, inverting the determinant ratio or
disabling rollback must each fail the replay.
