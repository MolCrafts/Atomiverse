# Bidirectional oscillator work

[Input](../../../../tools/openmm_oracle/inputs/bar_oscillator.json) and
[printed records](openmm-bar-work.jsonl) from OpenMM 8.6.1.dev-b399af4,
Reference platform. Reproduce from the repository root with

```sh
python tools/openmm_oracle/pin_bar_work.py --input tools/openmm_oracle/inputs/bar_oscillator.json --platform Reference
```

The pin uses two persistent contexts without stepping. OpenMM's
`openmmapi/src/Context.cpp` (`Context::getState`) requests potential energy
through `ContextImpl::calcForcesAndEnergy` and
`HarmonicBondForceImpl::calcForcesAndEnergy`. In
`platforms/reference/src/ReferenceKernels.cpp`,
`ReferenceCalcHarmonicBondForceKernel::execute` traverses the bonds via
`ReferenceBondForce::calculateForce` in `SimTKReference`.
`ReferenceHarmonicBondIxn::calculateBondIxn` uses half the spring constant,
so the input spring is $2K_s$ for $U_s=K_s r^2$.
Distances are Å, energies kcal/mol and temperature 300 K.
OpenMM's molar gas constant gives $RT=0.5961612775922495$ kcal/mol.

For each order 64 and 128, use the recorded distance for one type-1 bond,
zero rest length, and a 128 Å cube. All distances are below half the side.
Use $K_A=0.5$, $K_B=1$ in kcal/mol/Å². Order zero marks the separate
equal-endpoint case with both constants 0.5 and distance 1.25 Å.
Feed each source's (snapshot_id, Frame) pairs to
`atomiverse.sampling.bidirectional_work` with two real-unit Evaluate
drivers. The iterator checks identity and topology before every measurement.
For harmonic endpoints it resolves bond rows once, skips special-neighbor
shells and refreshes the coordinates and cell from each validated snapshot.
After the initial import, CUDA stages the validated coordinate columns in one
reusable pinned buffer for a single upload per snapshot.
The first evaluator retains one workspace, including CUDA uploads when
applicable. Reuse requires identical topology and unchanged spring terms
on both evaluators. Energies and coordinates are never reused.
Both backends apply the current cell's minimum image once per bond to obtain
$d^2$. Each spring contributes $K d^2$ for zero rest length and
$K(\sqrt{d^2}-r_0)^2$ otherwise. Sharing the distance and retaining the
direct difference avoids cancellation near equilibrium. OpenMP reduces both endpoint sums on the CPU. On CUDA,
CUB reduces the
two sums per block before atomic accumulation. For $B$ bonds and $S$
terms across both endpoints each backend does $O(BS)$ work, with no force
or virial output. Only the two energies return at the end of a snapshot.
Other evaluators retain separate imports.

Retain canonical energies and compare signed
work $(U_B-U_A)/RT$ for A and its negative for B. Match every endpoint,
source, direction, snapshot ID, temperature and unit style exactly.
Require finite FP64 values and relative errors at most 1e-9 against
OpenMM and between backends. For zero references require absolute errors
at most 1e-12 in kcal/mol or dimensionless work.

The infinite-space relative integral is $Z_s=(\pi RT/K_s)^{3/2}$.
Translation and momentum cancel, giving $\Delta f=1.5\ln 2=1.0397207708399179$.
The radial variable $x=K_s r^2/RT$ has density
$x^{1/2}e^{-x}/\Gamma(3/2)$, hence generalized Gauss–Laguerre weights
normalized separately per source. Use those weights only in external
population analysis, with equal total mass in each direction.

Bennett (1976), [JCP 22, 245–268](https://doi.org/10.1016/0021-9991(76)90078-4),
with the count convention of PyMBAR 4.0.3 `other_estimators.bar_zero`,
equates the sums of $1/(1+\exp(M+w_F-\Delta f))$ and
$1/(1+\exp(-M+w_R+\Delta f))$. For ordinary unweighted samples use
$M=\ln(N_F/N_R)$, for the normalized quadrature use zero.
Require absolute population error at most 1e-9 and agreement between
orders within 1e-10. The finite unequal-count sample tests the equation
without imposing a population result on it.

### Skew-cell image check

For cell columns $(10,3,0),(3,10,0),(0,0,10)$ Å and displacement
$(6,6,0)$ Å, subtracting either of the first two columns gives the
minimum squared distance of 25 Å². With zero rest lengths and spring
constants 1 and 2 kcal/mol/Å², the energies are 25 and 50 kcal/mol.
At 300 K the signed reduced works are $\pm 41.93496112489714$.

Each CUDA bond thread minimizes $\|Q^T d-Rn\|^2$ using the same reduced
lattice QR as the CPU. Size reduction and the Lovász condition give
$R_{ii}^2\le 2R_{i+1,i+1}^2$. Rounding from the last coordinate up gives
a squared residual at most $7R_{33}^2/4$. At fixed third coordinate the
first two contribute at most $3R_{22}^2/4$ under rounding. Going two
integers away from either rounded center costs at least $9R_{ii}^2/4$,
so three choices per level suffice. Round the remaining first coordinate
exactly for each of those nine pairs. Work is linear in bond count.
