# path/saddle-search

`dimer_saddle.cpp` is a standalone public C++ client. Compile it as C++20 and link to `atomiverse` with PATH enabled.


## Reference — dimer inverted-harmonic saddle

### Potential

\[
V=\tfrac12 x^2-\tfrac12 y^2
\]

First-order saddle at the origin. Analytic forces \(F=(-x,+y)\).

### Method

Henkelman–Jónsson dimer (J. Chem. Phys. **111**, 7010 (1999),
DOI 10.1063/1.480097): finite-difference rotation of mode \(N\), climb with
\(F^\dagger=F-2(F\cdot N)N\).

### Pass

- `converged() == true`
- distance of single atom to origin \(r < 0.1\) Å


## Cartesian dimer checks

The planar case starts at (0.35, 0.25) Å with δ = 0.01 Å, dR = 0.03 Å,
12 rotations, seed 42 and a budget of 300 iterations. Require the above
distance gate, reflected force norm below 0.02 eV/Å, rotational residual
below 0.001 eV/Å and negative curvature. The analytic planar mode is +y.

For the 3D checks use the same settings with a rotational tolerance of
1e−10 eV/Å. Compare nonzero energy, physical and modified force components,
mode, displacement, curvature and residual with relative tolerance 1e−9 in
FP64. For analytic zeros use absolute tolerance 1e−12 in the corresponding
units (eV, Å, eV/Å, eV/Å² or dimensionless). Modes are equivalent up to a
global sign. The fixed rotation fixture takes positive y.

### Signed quadratic and OpenMM samples

Run `python tools/openmm_oracle/pin_fr_cg.py tools/openmm_oracle/inputs/dimer_saddle.json`.
[OpenMM Reference 8.6.1.dev-b399af4 output](openmm.jsonl) records the
midpoint, initial ends, trial ends, accepted ends and translated midpoint,
in that order. The independent surface is
\(V=x^2-y^2+z^2\), so \(F=(-2x,2y,-2z)\) and the Hessian has eigenvalues
−2, 2, 2 eV/Å². At (0.15, 0.20, 0) Å the energy is −0.0175 eV and
the force is (−0.30, 0.40, 0) eV/Å.

For \(N=(0.6,0.8,0)\), the difference \(D=F_+-F_-=-2δHN\) is
(−0.024, 0.032, 0) eV/Å. Thus \(C=-D·N/(2δ)=-0.56\) eV/Å² and
\(p=|D-(D·N)N|=0.0384\) eV/Å. With \(C'=-p/δ\), the trial angle
\(\tfrac12\operatorname{atan2}(-C',2|C|)=\arctan(3/4)\) already
selects +y, giving curvature −2 eV/Å². The unit fixture fixes N.
The public client uses a seeded Gaussian mode. All stable directions
have the same eigenvalue, so the plane spanned by N and its rotational
residual contains the exact unstable mode for any nonstationary start.

Following Kästner and Sherwood, JCP **128**, 014106 (2008), equations 5–8,
fit \(C(φ)=C+a(\cos 2φ-1)+b\sin 2φ\) with \(b=C'/2\) and
\(a=(C-C_1+b\sin 2φ_1)/(1-\cos 2φ_1)\). The minimum occurs when
\((\cos 2φ,\sin 2φ)\) points opposite \((a,b)\), giving the minimizing
branch directly from half of atan2(−b,−a). Two force samples per direction
and linear vector work and storage suffice. Recheck the accepted direction
even at the rotation limit.

Reflection yields \(G=(-0.30,-0.40,0)\) eV/Å. For \(g=|G|>0\), advance
by \(sG/g\), with \(s=\min(dR,g/2)\) below unit force and dR otherwise.
One translation exhausts the single-step budget at (0.132, 0.176, 0) Å.
Require unconverged status and the final physical energy −0.013552 eV and
forces (−0.264, 0.352, 0) eV/Å. At the origin of the positive control
\(V=x^2+y^2+z^2\), all eigenvalues are +2, so zero force must never
certify a saddle.

### Coupled atoms

On the six Cartesian coordinates take \(V=R^TR-2(u^TR)^2\), with
\(u=(1,0,0,2,0,0)/\sqrt5\). The Hessian \(2I-4uu^T\) has eigenvalue
−2 along u and +2 on its five-dimensional orthogonal complement.
Reflection therefore gives \(G=-2R\). With initial x coordinates
(0.15, 0.20) Å and other coordinates zero, the energy is −0.0585 eV
and physical x forces are (0.14, 0.48) eV/Å. The first translation
multiplies both coordinates and forces by 0.88 and energy by its square.
The displacements differ by 0.006 Å. Restart there with force tolerance
1e−10 eV/Å and require convergence at the origin.

### Device replay and stop checks

Compile `dimer_saddle_cuda.cu` as CUDA C++20 with PATH and CUDA enabled
in double precision and link to `atomiverse`. The evaluator records the
initial midpoint, three pairs of endpoints (initial, trial and accepted)
and the translated midpoint. Recover the accepted mode from
\((R_+-R_-)/(2δ)\) and use one sign for all coordinates. Recompute curvature,
residual and reflected force from the recorded samples with the gates above.
At the signed restart with force tolerance 0.45 eV/Å, require acceptance on
iteration one even with an INT_MAX budget. The stored xx virial must be
\(xF_x=0.132(-0.264)\) eV. The coupled restart begins 0.22 Å from the
origin. Seven steps of 0.03 Å and one of 0.01 Å reach it, so acceptance
occurs on iteration nine. The planar example accepts on iteration 16.

The device evaluates the rotation and translation loops with nested
conditional graphs. Each verdict controls the next evaluation directly.
The host submits at most two chunks of eight iterations at a time. A
stream callback reports each completed chunk. A queued graph checks the
device verdict before sampling another midpoint. Require seven force calls
on the signed restart (one midpoint and three pairs), 39 on the stationary
positive quadratic with a budget of 19 (one midpoint and one pair per
iteration), and three when the first endpoint energy is invalid with an
INT_MAX budget (one midpoint and the initial pair). The midpoint retains its
packed forces and physical scalars while the endpoints are sampled. Parallel
dot products feed products directly into CUB reductions. Reducing the squared
projected components directly avoids cancellation near zero residual.
Work and storage per rotation are linear in atom count apart from the
physical force evaluations.

The CUDA client also compares two iterations on a tilted Lennard-Jones
pair with the CPU search. The 0.04 Å probes exceed the 0.01 Å neighbor
skin. Require identical tags, iteration counts and convergence, and compare
the force norm, energy, six stress entries, positions and forces at relative
tolerance 1e-9 in double precision and 2e-4 otherwise.

## Reference — IRC on Müller–Brown

- Fukui, *Acc. Chem. Res.* **14**, 363 (1981)
- Müller–Brown saddle (−0.822, 0.624), E ≈ −40.665
- Müller and Brown, *Theor. Chim. Acta* **53**, 75 (1979). See the adjacent
  chain-of-states reference for A → saddle 1 → C → saddle 2 → B. The positive
  y kick reaches A (−146.700), the negative kick C (−80.768). B (−108.167)
  lies beyond saddle 2.

For one unit mass, kick by ±0.15 along the normalized planar mode. At every
point including the kick and last update, compare E and each force component
to the independent string surface within 1e−10 absolute. With offsets u,v
from each Gaussian centre, sum g = A exp(a u² + b uv + c v²) for energy
and −g (2au + bv, bu + 2cv, 0) for force. Reusing g costs four exponentials
per sample. Stop at |F| < 0.05 or after 300 accepted updates of at most 0.02 along F.
Both final energies must be strictly below −50. Require the correct nearest
minimum within two steps plus √2 × 0.0005 for rounded planar coordinates.
Rejected trial steps are absent from the history. The separate 200-update case
allows a rise of at most 1.0 per update. Reversing the mode must exchange
both histories and fail the original direction check.

The refined pin solves F = 0 and diagonalizes the planar Hessian, summing
g (p pᵀ + [[2a,b],[b,2c]]) with p the exponent gradient. Orient the single
negative mode toward positive y. From ±0.001 along it, SciPy DOP853 follows
dr/dt = F, the same curve since ds/dt = |F|. Relative tolerances 1e−9 and
1e−12 must yield the same polished roots within 1e−10, with positive
curvature. The roots have energies −146.699517209954 and −80.767818129659.
Require endpoint distance ≤ 1e−9 and force norm < 1e−8 on both branches.
Repeating the positive kick for both endpoints must fail the basin check.

IRC halves uphill or direction-reversing trials from the last accepted
point and doubles the next trial length up to the requested maximum.
Within 32 machine epsilons times max(1, |E|), require decreasing force norm.
This bounds work to 65 trials per update with linear history storage.

From this directory with NumPy, SciPy and Atomiverse installed, regenerate and replay with

```sh
python3 -B pin_irc_muller_brown.py irc_muller_brown.json > irc_muller_brown.jsonl
python3 -B replay_irc_muller_brown.py
```
