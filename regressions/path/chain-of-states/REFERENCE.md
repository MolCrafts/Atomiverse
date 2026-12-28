# path/chain-of-states

Archived cases with independent oracle records.


## Reference — CI-NEB on the Müller-Brown surface

### The surface

K. Müller, L. D. Brown, "Location of saddle points and minimum energy paths by a
constrained simplex optimization procedure", *Theor. Chim. Acta* **53**, 75 (1979).

$$
V(x,y) = \sum_{k=1}^{4} A_k \exp\!\big[a_k (x-x_k^0)^2 + b_k (x-x_k^0)(y-y_k^0)
                                        + c_k (y-y_k^0)^2\big]
$$

| k | A    | a    | b    | c    | x⁰   | y⁰  |
|---|------|------|------|------|------|-----|
| 1 | -200 | -1   | 0    | -10  | 1    | 0   |
| 2 | -100 | -1   | 0    | -10  | 0    | 0.5 |
| 3 | -170 | -6.5 | 11   | -6.5 | -0.5 | 1.5 |
| 4 | 15   | 0.7  | 0.6  | 0.7  | -1   | 1   |

It is the standard proving ground for saddle-point methods — two-dimensional, so the path
can be drawn; analytic, so the forces are exact; and possessing **three** minima and
**two** saddles, so a method that merely finds *a* stationary point is not yet right.

Dimensionless. This is a model surface, not a molecule, so the engine's eV/Å carry no
meaning here and the published numbers are used as-is.

### Stationary points (literature)

| Point         | x       | y      | V        |
|---------------|---------|--------|----------|
| Minimum A     | -0.558  | 1.442  | -146.700 |
| Minimum B     |  0.623  | 0.028  | -108.167 |
| Minimum C     | -0.050  | 0.467  |  -80.768 |
| **Saddle 1**  | **-0.822** | **0.624** | **-40.665** |
| Saddle 2      |  0.212  | 0.293  |  -72.249 |

### What this case pins

A band from minimum **A** to minimum **B** follows the minimum energy path
`A → saddle 1 → C → saddle 2 → B`. It crosses **both** saddles, and the rate-determining
one is the higher: **saddle 1**.

```
climbing image  ->  x = -0.8219   (literature -0.822)
                    y =  0.6244   (literature  0.624)
                    V = -40.6648  (literature -40.665)
barrier from A  ->  106.0352      (literature  106.035)
converged in 207 iterations, 14 ms
```

**The barrier is the assertion, and the climbing image is why it is trustworthy.** A
plain NEB band does not sit on the saddle — the spring forces hold the images at roughly
even spacing along the path, and the highest of them straddles the barrier rather than
standing on it. Reading a barrier height off a plain band therefore reports whatever the
image spacing happened to give, and it is always **too low**. The climbing image has its
parallel force *inverted*, so it walks uphill along the path while still relaxing
perpendicular to it, and it converges **onto** the saddle. The 1e-4 agreement above is
what that buys.

This case would still "pass" a loose tolerance without the climbing image, which is why
the tolerance on the saddle *position* is 0.02 and not 0.1: at 13 images the plain band's
highest image sits visibly off the saddle.

### What this case does NOT pin

The tangent estimator is exercised but not isolated. The improved tangent
(Henkelman & Jónsson, *J. Chem. Phys.* **113**, 9978 (2000)) exists to suppress kinks
that appear where the band is stiff and the energy varies rapidly along it; the
Müller-Brown path is smooth enough that the naive bisector tangent would also converge
here, just less cleanly. A case that genuinely discriminates the two would need a stiff
band — that belongs in `benchmarks/`, against an external engine.

### References

- K. Müller, L. D. Brown, *Theor. Chim. Acta* **53**, 75 (1979) — the surface.
- G. Henkelman, B. P. Uberuaga, H. Jónsson, "A climbing image nudged elastic band method
  for finding saddle points and minimum energy paths", *J. Chem. Phys.* **113**, 9901
  (2000) — the climbing image.
- G. Henkelman, H. Jónsson, "Improved tangent estimate in the nudged elastic band method",
  *J. Chem. Phys.* **113**, 9978 (2000) — the tangent.


## Reference — string method on Müller–Brown

- E, Ren, Vanden-Eijnden, *Phys. Rev. B* **66**, 052301 (2002)
- Müller & Brown, *Theor. Chim. Acta* **53**, 75 (1979)

The projected evolution follows [E, Ren and Vanden-Eijnden](https://doi.org/10.1103/PhysRevB.66.052301).
For $u=x-x^0$, $v=y-y^0$ and each Gaussian $g=A\exp(au^2+buv+cv^2)$
from the table above, sum $g$ for energy and
$-g(2au+bv,bu+2cv,0)$ for force.

Start 21 equally spaced images on the segment A to B at z = 0.
With unit neighbor chord $t$, use $p=F-(F\cdot t)t$ on the evaluated band.
For stability on steep slopes, cap the nominal step of 0.002 so that
$|\Delta r|=\min(0.002|p|,|r_{i+1}-r_{i-1}|/4)$ along $p$.
A zero chord uses the full unprojected step. Keep the endpoints fixed
and interpolate along cumulative Cartesian arc length. Increasing target
lengths require only one forward segment scan. Work and storage for the
update are linear in images times atoms, excluding force evaluation.
Stop after 80 updates or when the maximum perpendicular norm falls below 0.2.

With PATH enabled and the matching Python extension, run from this directory.

```sh
python3 pin_string_muller_brown.py string_muller_brown.json > string_muller_brown.jsonl
python3 replay_string_muller_brown.py
```

The FP64 replay requires endpoint displacements below $10^{-9}$ and
$|E_{max}+40.665|<15$. At every returned coordinate compare both energy
accessors and each physical force component to the formula within
$10^{-10}$ absolute in model units. Check the maximum against the largest
analytic image energy to the same bound. A callback adding one energy unit
with unchanged forces must pass the broad saddle check and fail the image
energy check. Report the update count and convergence separately. These
checks establish a saddle neighborhood and consistent final evaluations.
They make no claim of saddle convergence or image insertion.

## Tagged quartic bond

Run from the repository root with a matching molpy and an extension built
with PATH and CLASS2.

```sh
cd regressions/path/chain-of-states
python3 -B pin_double_well.py double_well.json > double_well.jsonl
OMP_NUM_THREADS=1 python3 -B replay_double_well.py
```

The pin uses Python fractions and the input deck alone. In metal units the
Class2 bond between tags 41 and 7 has $q=r/\mathrm{Å}-2$,
$V=(q^4-2q^2)$ eV and slope $4q(q^2-1)$ eV/Å. The minima at 1 and 3 Å
have energy −1 eV. At 2 Å the energy is zero, giving a 1 eV barrier.
Fixed-center stretching has no transverse force. Six equally spaced images
start off the saddle, so ordinary NEB underestimates the barrier. One
iteration during warmup must also leave climbing inactive and unconverged.

For the three-image pin only the second atom moves along x. At 1.75 Å the
physical x forces are (+15/16, −15/16) eV/Å. Equal spacing cancels the
spring. Removing the tangent component gives (+15/16, 0), reflecting it
gives (+15/16, +15/16). Check each nonzero component to 1e−9 relative and
each zero to 16 double epsilons in eV/Å. Require frozen endpoints, an
active climber, every interior atomic projected force norm below 1e−8 eV/Å
and barrier error at most 1e−6 eV.

The replay uses the improved tangent and climbing rule cited above. For
unit tangent $t$, adjacent Cartesian distances $d_+,d_-$ and physical force
$F$, ordinary images use $F+[k(d_+-d_-)-F\cdot t]t$ and the climber uses
$F-2(F\cdot t)t$. The L-BFGS recursion uses the negative projected force
and caps the largest displacement by scaling the entire direction. The
coupled force need not be conservative, so there is no energy line search.
For M images, N atoms and history length m, projection costs O(MN) and
the two-loop update costs O(mMN) time and storage.

## OpenMM samples and closed-form string updates

Run from the repository root with OpenMM 8.6.1 and a PATH-enabled Python build.

```sh
python -B tools/openmm_oracle/pin_string_method.py tools/openmm_oracle/inputs/string_method.json > regressions/path/chain-of-states/string_openmm.jsonl
python -B regressions/path/chain-of-states/replay_string_openmm.py
python -B regressions/path/chain-of-states/replay_string_muller_brown.py
```

OpenMM Reference supplies physical energies and forces at prescribed
coordinates. The printed records include its full version. In
[OpenMM 8.6.1](https://github.com/openmm/openmm/tree/8.6.1),
`CustomExternalForceImpl::calcForcesAndEnergy` dispatches to
`ReferenceCalcCustomExternalForceKernel` in
`platforms/reference/src/ReferenceKernels.cpp`. Its initialization compiles
the expression and its Lepton derivatives. At execution,
`ReferenceCustomExternalIxn::calculateForce` subtracts derivatives from the
forces. One model length maps numerically to one nm, one energy to one
kJ/mol, and one step to one nm² mol/kJ. The model ignores the exchange
label on the Frame.

The path reference is the projected evolution above. OpenMM supplies no
string optimizer. For each particle the double well has
$V=(x^2-1)^2+(y^2+z^2)/2$ and $F=(4x(1-x^2),-y,-z)$. The input deck gives
the initial bands and explicit post-update probes for the following cases.

- The five images from $(-1,0,0)$ to $(1,0,0)$ have spacing $1/2$ and
  exactly zero normal force. One update meets the stop test. The saddle
  energy and forward barrier must each be within $10^{-9}$ of one.
- At endpoint height one, each interior projection is $(0,-1,0)$.
  Equality with the threshold one exhausts the one-update budget.
  After a step of $1/8$, the two outer segments have length
  $a=\sqrt{17}/8$ and the inner segments length $1/2$. The first
  quarter target lies a fraction $(2a+1)/(4a)$ along the first segment.
  Reflect it about $x=0$ for the third quarter. The center is $(0,7/8,0)$.
  Equal arc targets need not yield equal straight chords across bends.
- For two particles the midpoint x forces are $(0,1.5)$ and the x chord
  is $(2,1)$. Removing $1.5/5$ times that chord gives $(-0.6,1.2)$.
  The y and z forces are unchanged. The displacement is orthogonal to the
  chord and below the cap, so both new segments have the same length and
  redistribution leaves the moved midpoint in place.

Check each sampled energy, force component, coordinate and last projection
to $10^{-10}$ absolute, with exact symmetry zeros on the straight band.
The Müller–Brown samples cover both endpoints. The companion analytic
replay checks all 21 returned images with the bounds above. Reaching 80
updates does not imply convergence. As a negative control, zero the
tangent dot product before projection in `StringMethod::evolve_once_`,
rebuild and rerun the OpenMM replay. The straight band must fail because
the longitudinal forces at the quarter images survive.

### Native CUDA string

Run the same replay with the additional argument `--cuda`. The native
surfaces share the analytic derivatives in `core/path/internal/string_surface.h`.
Each tile sums over a disjoint atom range of one image. Block sums accumulate
the squared chord length and force dot chord, so subtracting the chord times
their ratio removes the tangent component. A zero chord keeps the full force.
The step is capped at one quarter chord length. A prefix sum of distances
between evolved images gives the arc coordinates. Each target finds its first
upper knot by binary search before interpolation into the original band.
For M images of N particles each update costs O(MN + M log M) work and
O(MN) storage. Physical results are evaluated again after the last update.

### Coupled double well and interior parity

The chain adds a zero-rest-length harmonic bond between consecutive rows,
as in OpenMM's `HarmonicBondForce`. For each particle gather
$k(r_j-r_i)$ from each neighbor and count the energy only for $j=i+1$.
This costs linear work per image and requires no force scatter. In the
two-row chain pin the spring adds opposite y forces of magnitude 0.25.
The midpoint projection therefore moves only row two, by −0.125 along y.

For a larger check use 32 images, 20 updates, step 0.002, zero stop
tolerance and $k=0.5$. Add $0.03\sin(1.7i)$ to each component of
$(-0.9,0.25,-0.5)$ and $(0.8,0.375,-0.5)$ for rows 0 through 1023.
Compare every returned energy and physical force against OpenMM at
the same positions to the absolute bound above.
Compare each interior projected force component to CPU at relative
tolerance $10^{-9}$ across repeated runs. Both backends carry rounding
residuals in the force dot chord, squared chord and squared segment length.
CUDA reduces pairs of doubles per tile. Each tile uses the previous value
returned by the atomic addition to recover the rounding error and adds
that error and its local residual to a second accumulator. The next kernel
combines both parts before division or square root.

The CUDA replay also compares every interior Müller–Brown coordinate,
physical force and last projection to CPU at relative tolerance $10^{-9}$.
Repeated projection on the steep surface amplifies rounding. Both paths
use the squared chord directly, fused multiply-adds and compensated
arc lengths. The parallel prefix scan carries a two-term sum. For the
Gaussian terms, range reduction by multiples of log 2 leaves a residual
of magnitude at most 0.347 for the degree-14 exponential series.
