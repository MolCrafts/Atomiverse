# Local torsion closure at equal energy

Analytic oracle, using the delta-function change of variables and the
acceptance rule of Hastings, *Biometrika* **57**, 97–109 (1970),
[doi:10.1093/biomet/57.1.97](https://doi.org/10.1093/biomet/57.1.97).
For driver angle q, dependent angles u and closure C(q,u) = 0, integrating
δ(C) over one nonsingular root gives weight exp(−βU)/D with
D = |det ∂C/∂u|. A reversible symmetric driver therefore accepts with
min(1, exp(−βΔU) D_old/D_new). This check concerns one deterministic
local branch. It gives no root counts or continuous-chain mixing estimate.

## Exact pins

Start at (4,4,4) in a cubic box of side 30 in LJ units. With Cartesian
unit vectors X,Y,Z and s = ±1/8, accumulate the following vectors in order.

* ConRot uses X, Y+sZ, X−sZ, Y, Z, X, Y.
* Parallel rotation uses X, Y+sZ, X, Y+Z, Z, X. The last bond is outside
  the six-bead path.

Changing s to −s preserves lengths and consecutive dot products.
Rotating around X by −2 atan(s) moves bead 2 by −2sZ. Only parallel
rotation also translates beads 3 onward by that amount. Both endpoints
have identical harmonic energy Σ 0.75(r−1)² at T = 1.

For parallel rotation the three orientation rates are the dependent
unit axes. Their absolute triple product is (1−s)/√(2(1+s²)).
For ConRot append a free rotation around the final bond to the five
dependent rotations. At the anchor this column has zero velocity and
unit angular rate along the final direction. Expansion along it removes
the unconstrained spin, leaving the three positional and two transverse
constraints up to orthogonal basis changes. Moving the velocity origin
to bead 3 adds linear combinations of the angular rows and preserves
the determinant. Each raw column is (axis, offset × axis), where offset
runs from bead 3 to a point on the axis. The six moments in path order
are (−s,s,−1), zero, zero, X, Y−Z and (X+Y+Z)×Y = Z−X.
Permutation expansion gives |1+s−s²|. Divide by the product of axis
lengths 1+s². For both moves normalization cancels between signs.
The original candidate ending in Z gave equal raw magnitudes 1/8 and
was discarded before MC measurements.

Run in this directory with the same C++ standard library as the extension.

```sh
python3 -B pin.py
c++ -std=c++20 draws.cpp -o "${TMPDIR:-/tmp}/draws"
"${TMPDIR:-/tmp}/draws" | python3 -B replay.py
```

Python 3.12.16 printed the following exact values in (+,−) order.

| Move | Raw magnitudes | Forward, reverse ratios | Stationary weights |
| --- | --- | --- | --- |
| ConRot | 71/64, 55/64 | 71/55, 55/71 | 55/126, 71/126 |
| Parallel | 7/8, 9/8 | 7/9, 9/7 | 9/16, 7/16 |

## Fixed protocol

Use 16,384 independent one-step replicas per mover. Sample starting
signs from the exact weights using Python Random seeds 20261227 and
20261228 respectively. Split mt19937_64 seeds 1 through 100000 by
parity (even ConRot, odd parallel). Choose between two identical
paths so selection consumes a nondegenerate draw, then sample
a signed uniform driver d in [−1,1]. Queue each eligible seed in order
by driver sign, requiring max_angle = |2 atan(s)/d| ≤ π.
Take the next seed for the required direction without selecting on
the acceptance uniform. This constructs a symmetric two-state flip.
A missing proposal fails the replay. Singular proposals are checked
separately as self-transitions.

Require every decision to match the uniform comparison. For each
direction and the final plus fraction require |observed−p| ≤
5√(p(1−p)/N) with its own trial count N. An uncorrected flip predicts
1−p_plus outside that band for both fixtures. Require FP64 relative
ratio error ≤ 1e−8, position and bond errors ≤ 1e−8 in unit driver
lengths, bend cosine errors ≤ 1e−8, exact rollback coordinates and
absolute energy error ≤ 1e−10. The native launch tests check geometry
and ratios directly. Setting the shared log correction to zero must
fail both ratio checks and both public rejection cases.
