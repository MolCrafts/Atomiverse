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
drivers. At each endpoint, the harmonic bond arithmetic takes linear
time in the number of bonds. The public `Evaluate` path also
imports the Frame once per snapshot for harmonic endpoints. The CPU drivers run on independent
Frames and return only their energies. CUDA resolves the first snapshot's
tags and uploads the fixed topology and coefficients once per iterator.
The Python iterator checks identity and topology before every measurement.
A thread per bond applies the current cell's minimum image once to obtain
$d^2$. Each spring contributes $K d^2$ for zero rest length and
$K(\sqrt{d^2}-r_0)^2$ otherwise. Sharing the distance and retaining the
direct difference avoids cancellation near equilibrium. CUB reduces the
two sums per block before atomic accumulation. For $B$ bonds and $S$
terms across both endpoints the kernel does $O(BS)$ work, with no force
or virial output. Only the two energies return at the end of a snapshot. Other evaluators retain
separate imports. During import, `build_special_list()`
visits neighbors up to three bonds away and sorts each shell by row.
For independent dimers each atom has just one neighbor, so the topology
preparation also takes linear time. Each endpoint starts with a fresh energy accumulator.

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
