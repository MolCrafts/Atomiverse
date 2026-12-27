# Free and harmonically trapped ring polymers

Run from the repository root with the Python package built with PATH and MD.
The first command uses only the Python standard library. Each line records
the formula revision, interpreter version, inputs and independent predictions.

```sh
python3 -B regressions/path/pimd/pin_harmonic.py regressions/path/pimd/harmonic.json > regressions/path/pimd/analytic.jsonl
python3 -B regressions/path/pimd/check_harmonic.py
python3 -B regressions/path/pimd/check_harmonic.py --device cuda
```

The two archived C++ clients illustrate the old API checks. Their short
trajectories do not provide equilibrium statistics.

## Hamiltonian and propagation

See Chandler & Wolynes, J. Chem. Phys. **74**, 4078 (1981), Tuckerman,
*Statistical Mechanics: Theory and Molecular Simulation*, path integrals
chapter, and [Ceriotti et al., J. Chem. Phys. **133**, 124104
(2010)](https://doi.org/10.1063/1.3489925) for the cyclic representation
and normal-mode propagation. We use the thermal bead mass
\(M=m\,\mathrm{mvv2e}\), \(\beta=1/(k_BT)\), \(\hbar=h/(2\pi)\) and

\[
U=\tfrac12\sum_s[\kappa|r_s-r_{s+1}|^2+K|r_s|^2],\qquad
\kappa=MP/(\beta\hbar)^2 .
\]

The last link wraps to zero. Both links count at P=2. The trap stiffness
K applies to each bead. A physical potential averaged over beads uses
\(K=k_{\rm physical}/P\). LJ uses reduced constants of one. Metal uses
Å, ps, eV, K and g/mol with the exact SI values of h, Boltzmann's constant,
the elementary charge and Avogadro's constant.

For mode j the stiffness is \(a_j=K+4\kappa\sin^2(\pi j/P)\).
With \(w=\sqrt{a_j/M}\), the pin records \((c,b,d)=(\cos wt,
\sin(wt)/w,-w\sin wt)\). Then \(Q'=cQ+bV,\ V'=dQ+cV\).
The free centroid has coefficients (1,t,0). The independent bead x and vx
pins start at the supplied centroid plus displacement and impulse times
\(\delta_{s0}-1/P\). Every internal complex Fourier amplitude is then
equal, so the real response is the sum of the individual responses weighted
by \(\cos(2\pi js/P)/P\). The impulse unit test checks every bead for all four cases.

The engine keeps real mode coordinates between observations. The centroid
and even-P Nyquist columns have normalization \(1/\sqrt P\), the paired
sine and cosine columns \(\sqrt{2/P}\). Only the constant column survives
the bead average, so the centroid is \(Q_0/\sqrt P\). The rotation and
internal norm cost O(NP) per observation for N atoms, with O(NP)
storage. The impulse test evaluates the Fourier basis on demand to reconstruct
one atom’s x and vx in O(P²) time.

## Device calculation

One Philox subsequence per internal Cartesian coordinate produces a pair of
independent standard normals for position and velocity. The GPU scales them
by the canonical standard deviations below. CPU and GPU draws therefore
have the same distribution with different sample sequences. The impulse tests load identical real
modes on both devices and check the internal norm at 1e-9 relative and
reconstructed bead x and vx at 1e-12 absolute.

Rotations compose by angle addition. Each observation uses one rotation
by the full elapsed time, caching coefficients per row until the interval
changes. One thread advances each Cartesian mode and contributes its
internal squared displacement to a block sum. CUB reduces those partials,
then a scalar kernel divides by PN. Only the centroid positions and
squared radius return to pinned host memory on the private stream. The cost remains O(NP) even for many
blocks between observations. Both replays compare a split trajectory with
one uninterrupted interval and check the zero z centroid and input vz
exactly. The Frame retains its input velocities.

## Public checks

The public replay checks replica count, spring, centroid and free expectation.
It also checks internal phase through the reported squared radius. Orthogonality
makes this observable a sum of squared internal coordinates divided by P.
Each square contains a constant and a sinusoid at twice its mode frequency.
For the shift E by one observed interval t, the sequence therefore satisfies

\[
(E-1)\prod_{j=1}^{\lfloor P/2\rfloor}
(E^2-2\cos(2w_jt)E+1) R_g^2 = 0 .
\]

Predict two successive values using the monic polynomial. Nonzero deterministic
checks use relative tolerance 1e-9. The z centroid vanishes by symmetry.
Allow 64 P machine epsilons times the larger of one and the largest initial
coordinate magnitude for transform and summation roundoff in these draws.
Controls change the spring by 1%, add 0.1 rad to an internal phase and
insert an extra β into the free expectation. Each must fail its check.

Independent Cartesian internal coordinates have variance \(1/(\beta a_j)\)
and velocities have variance \(1/(\beta M)\). Gaussian fourth moments give

\[
\mu=\frac{3}{P\beta}\sum_{j>0}a_j^{-1},\qquad
\operatorname{Var}(R_g^2)=\frac{6}{P^2\beta^2}\sum_{j>0}a_j^{-2}.
\]

For K=0, the sum of squared cosecants is \((P^2-1)/3\), giving
\(\mu=\hbar^2\beta(1-P^{-2})/(4M)\). The previous extra β was incorrect.
Use one observation from each of S=4096 independent initializations per
case (seeds 62537 through 66632). Require the mean squared radius within
\(\mu\pm5\sqrt{\operatorname{Var}(R_g^2)/S}\). Subsequent observations
of the first seed serve only the phase and continuation checks.

For P = 2, 3, 4 and 5 respectively, the CUDA replay gave mean squared
radii 0.00629792649, 0.00188934263, 0.00844836999 and 0.03849989209 in
the corresponding squared length units. All four fall inside the archived
intervals. Deterministic centroid, link stiffness and free expectation
agreed with CPU to 1e-9 relative, with exact zero z. Multiplying the
device driver's spring by 1.01 changed the first stiffness from
44.4132198049 to 44.8573520030 and failed the unmodified replay.

## Local PILE

Use Ceriotti et al., JCP 133, 124104 (2010), [section II.C, equations
26–36](https://arxiv.org/pdf/1009.1045), with the finite-P Hamiltonian
above. Write θ = kBT, Ωj² = (aj − K)/M and wj² = aj/M. The centroid
friction is 1/τ and the internal friction is γj = 2Ωj even in a trap.
Each velocity half-step maps V to A V + B ξ with independent unit normal
ξ, A = exp(−γ dt/2), B² = θ(1 − A²)/M. Two such steps surround one exact
rotation. The persistent orthonormal modes need O(PN) work per step.
Use relative error 1e-12 for coefficients and prescribed draws, or 64
machine epsilons times the input scale for zeros. Split runs must agree
exactly in the same build. The harmonic checks above remain unchanged.

For c = cos(w0 dt), d = sin(w0 dt)/w0 (dt when free), the one-step
centroid position has mean c x + d A0 v and variance d² B0²/P.
Internal modes stay canonical. Two rotations separated by damping A²
give position correlation ρj = cos²(wj dt) − Aj² sin²(wj dt).
Gaussian fourth moments give the covariance of squared radii two steps
apart as 6(θ/P)² Σj>0 ρj²/aj² per atom. For N independent atoms divide
both radius variance and covariance by N.

Use 4096 independent seeds per original case, including a three-atom
repeat. Also use 65536 seeds at P=2 with dt=0.075 so the internal phase
is about one radian. Doubling friction shifts the normalized covariance
by about 0.04, compared with a sampling error near 0.004. Use one pair
(steps 1 and 3) per seed. Accept five standard errors for means
(σ/√S), centroid variances (σ²√(2/(S−1))) and covariance (sample deviation
of products centered on the analytic mean divided by √S).

From the repository root, regenerate and replay with

```sh
python3 -B regressions/path/pimd/pin_harmonic.py regressions/path/pimd/harmonic.json | python3 -B regressions/path/pimd/pin_pile.py regressions/path/pimd/pile.json > regressions/path/pimd/pile.jsonl
python3 -B regressions/path/pimd/check_pile.py
```
