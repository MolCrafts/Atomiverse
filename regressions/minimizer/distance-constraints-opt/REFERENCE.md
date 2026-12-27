# Fixed-cell distance minimization

## Independent inputs and results

From the repository root, with OpenMM 8.6.1 installed, run

```sh
python tools/openmm_oracle/pin_distance_constraints_opt.py tools/openmm_oracle/inputs/distance_constraints_opt.json
```

`openmm.jsonl` records the Reference platform output. Lines 1, 5 and 8
evaluate the exact minima (0.25, 0.25 and 1 eV). Lines 2, 6 and 9 use
`applyConstraints`. The dimer position checks use lines 2 and 6. A coupled
projection is nonunique, so the chain check uses the final analytic minimum.
Line 4 uses `applyVelocityConstraints` on the tilted dimer with equal mobile
masses and mobile forces supplied numerically as velocities. The projected
vectors are (0, −1, −1) and (0, 1, 1). Fixed particles have zero mass.

Lines 3, 7 and 10 are independent minimizations. Their maximum relative
length errors are 1.11e-16, 1.11e-16 and 7.20e-13. The chain has a maximum
position error of 6.98e-9 Å. Use the exact stationary solution for the
force and reaction checks. OpenMM 8.6.1 dispatches from
`openmmapi/src/LocalEnergyMinimizer.cpp` through
`platforms/reference/src/ReferenceKernels.cpp`. In its `SimTKReference/`
directory, `ReferenceMinimize.cpp` (`minimize`, `evaluate`) uses an escalating
spring penalty and a final projection. `ReferenceConstraints.cpp` selects
the solver. `ReferenceCCMAAlgorithm.cpp` (`applyConstraints`) tests squared
lengths and projects velocities along bonds.

Build `minimize.cpp` as a C++20 executable linked with `atomiverse` with
MINIMIZER enabled and double storage and work. Run without arguments for the
public Minimize replay. Passing an argument changes the requested lengths
by 0.01 Å while keeping the reference fixed and must return nonzero.

| FP64 observable | Bound |
| --- | --- |
| Maximum fractional length error | 1e-12 |
| Maximum projected force norm at a minimum | 1e-10 eV/Å (driver requests 1e-11) |
| Energy, positions, each physical force, distance reaction, gradient and each virial component | 1e-9 relative for nonzero values |
| Analytic zeros | 1e-10 absolute in eV, Å or eV/Å as appropriate |
| Fixed coordinates | exact |

## Closed form

Use Å and eV, $k=1$ eV/Å², $c=(8,8,8)$, $u=(1,2,2)/3$, $D=3$.
For each mobile row $i$ the tether to its fixed center $a_i=c+t_iDu$
contributes $k|x_i-a_i|^2/2$. The harmonic coefficient in Atomiverse is
$k/2$. Constraint bonds have zero coefficient. The dimers use
$t=(-1/2,1/2)$ and $d=2,4$. The chain uses $t=(-1,0,1)$ and $d=2$.

For the dimer write $m=(x_1+x_2)/2$ and $v=(x_2-x_1)/d$. The energy is
$k|m-c|^2+k|dv-Du|^2/4$. On the unit sphere it is minimized by $v=u$
and $m=c$. For the chain relax both equalities to lengths at most $d$.
This convex problem has the feasible solution $x_i=c+t_i d u$ with both
multipliers $k(D-d)/d>0$ for half squared-length constraints. Stationarity
and complementary slackness prove optimality, also for the equalities.

With $S=\sum_i t_i^2$ the minimum energy is $kS(D-d)^2/2$.
The mobile physical forces are $F_i=kt_i(D-d)u$. The anchors carry
$-F_i$. Distance reactions on mobiles are $-F_i$ and vanish on anchors.
The tether virial is $-kS(D-d)^2 uu^T$ and the distance correction is
$-kSd(D-d)uu^T$. Their sum is $-kSD(D-d)uu^T$ in xx yy zz xy xz yz
order. For line 4 the first physical force is $f=(1/2,-1,-1)$, the
second is its negative, and the virial is $-2ff^T+e_x e_x^T$.
These reaction and virial identities provide the independent pins.

## Direct projection

For minimum-image separations $r_e$, set $g_e=(r_e^2-d_e^2)/2$,
$J=\partial g/\partial x$ and $W$ equal to identity on mobile rows and
zero on fixed rows. Solve $A\lambda=JWF$ with $A=JWJ^T$. Then
$R=-J^T\lambda$, $p=W(F+R)$ and $Jp=0$. The directional derivative is
$-|p|^2$. Accumulate $r_e\otimes(-\lambda_e r_e)$ into the physical
virial. Retract the initial state and each bounded Armijo trial by
recomputing $J$ and applying $-WJ^TA^{-1}g$ until the squared distances
lie between $d_e^2(1\pm\epsilon)^2$. Restart trials from the same feasible
state. No penalty enters the energy.

The cached graph separates independent components. A dimer preserves its
midpoint or fixed endpoint and normalizes its separation in constant time.
For up to 24 active edges, Cholesky costs $O(m^3)$ for $m$ edges and
rejects dependent rows even for a zero right-hand side. Larger trees with
at most one fixed vertex have independent rows by leaf elimination.
Each diagonally preconditioned CG iteration applies $J^T$, $W$ and $J$
in linear time and space. The stopping threshold on the preconditioned
residual norm is 1e-14 relative, with a budget of $4m$ iterations.

## CUDA replay

Compile the same client as CUDA C++20 to select the CUDA driver. The FP64
bounds above apply unchanged. The separate mixed and single unit comparisons
use a fractional length tolerance of 5e-6 and absolute differences up to
2e-4 for the 32-atom chain and shorter graphs in the same units.

The component graph uses the same host tag resolution as the CPU method.
A thread handles each independent dimer. A block follows one short coupled
component through Newton corrections. For small graphs the lanes factor
one row each in shared memory. For larger trees they alternate edge and
vertex passes over signed incidence lists. Trees exceeding a block use a
cooperative grid sized to the largest tree and capped by device occupancy.
Grid barriers separate incidence passes, and block sums accumulate into a
shared device scalar for each CG reduction. Vertices with up to 24 incident edges gather their own terms of
$WJ^T p$. For higher degrees, the edge threads accumulate signed terms
atomically into the vertex vector before each edge computes its row of
$JWJ^T p$. The reaction uses the same split without the mobility mask. The work
bounds above are unchanged and workspace is linear outside the bounded
local factors. Block reductions combine the slope, maxima and virial.

The search schedules a bounded number of force calls. A failed projection
exposes the last feasible origin to the evaluator and cannot be accepted.
After acceptance the trial predicate disables further force work. The terminal
mask preserves the physical force words and corrected stress through
already submitted work. A pinned completion word and stream callback limit
submission to two batches of 32 moves. The replay checks the preceding
budget, the first converged move and a fresh run with a 2^40 move budget.
