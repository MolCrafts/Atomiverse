# Basin hopping on a radial double well

Use the Wales–Doye transformation $\tilde U(X)=U(Q(X))$ with a complete
local minimization $Q$ (J. Phys. Chem. A 101, 5111–5116, 1997,
[DOI](https://doi.org/10.1021/jp970984n)). The ordering follows SciPy
1.18.1, scipy/optimize/_basinhopping.py, BasinHoppingRunner.one_cycle,
RandomDisplacement and Metropolis.accept_reject.

In metal units, bond two atoms with $K=57/200$ eV/Å² and rest length 2 Å.
Add a full-weight shifted Lennard-Jones interaction with $\epsilon=1$ eV,
$q=19/40$, $\sigma=q^{1/6}$ Å and cutoff 1.5 Å. For distances in Å set
$x=q/r^6$ and $q_c=152/3645$. Below cutoff the energy in eV is

$$ U=K(r-2)^2+4(x^2-x-q_c^2+q_c). $$

At 1 Å the slope is $-2K+24q(1-2q)=0$ and curvature is
$2K+24q(26q-7)>0$. Above cutoff only the bond remains, with minimum
at 2 Å and curvature $2K$. The cutoff slopes are positive from the left
and negative from the right. With $T=(E_2-E_1)/(k_B\ln 2)$ the uphill
probabilities at T and T/2 are 1/2 and 1/4. Downhill and equal moves
have unit probability. Use absolute tolerances of 1e-8 Å for separation,
1e-12 eV for energy and 1e-12 for probability.

Run `python3 -B regressions/minimizer/basin-hopping/pin.py` for the
independent Decimal values.

Python 3.12.16 printed the following values (rounded here).

| r (Å) | E (eV) | T (K) | Uphill | Downhill | Equal |
| --- | --- | --- | --- | --- | --- |
| 1 | -0.5526520394549912408 | 9252.379273311378 | 0.5 | 1 | 1 |
| 2 | 0 | 4626.189636655689 | 0.25 | 1 | 1 |

Run `python -B regressions/minimizer/basin-hopping/replay.py` with the
built Python package. It uses a 20 Å cube, displacements up to 0.85 Å
per axis, and L-BFGS with a 250-iteration budget per quench. Starting
from 1.01 Å, seed 42 tests rejection and the next move, and seed 23 tests
uphill acceptance followed by an equal-energy move from the outer well.
Starting from 1.98 Å, seed 3 tests downhill replacement. These seeds
use libstdc++ uniform draws. Each prefix repeats from the same input.

One initial minimization and one per proposal dominate cost. Cartesian
moves cost O(N) per proposal. Only current, trial and best Frames are
needed, independent of the number of attempts.
