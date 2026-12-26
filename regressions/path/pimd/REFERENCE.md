# Free and harmonically trapped ring polymers

Run from the repository root with the Python package built with PATH and MD.
The first command uses only the Python standard library. Each line records
the formula revision, interpreter version, inputs and independent predictions.

```sh
python3 -B regressions/path/pimd/pin_harmonic.py regressions/path/pimd/harmonic.json > regressions/path/pimd/analytic.jsonl
python3 -B regressions/path/pimd/check_harmonic.py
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
of the first seed serve only the phase check.
