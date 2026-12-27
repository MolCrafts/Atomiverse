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

For the six-image deck the first converged evaluation on CPU is 23,
with climbing image 2 (zero-based). The replay checks budgets 22, 23 and
24 to distinguish budget exhaustion from convergence on the last allowed
evaluation. This count checks controller behavior. The quartic supplies
the independent barrier and force values.

## Tagged two-bond band

Run in this directory with OpenMM and NumPy for the pin, then use the
same Atomiverse build as for the quartic.

```sh
python3 -B pin_openmm.py openmm_bonds.json > openmm_bonds.jsonl
OMP_NUM_THREADS=1 python3 -B replay_openmm.py --device cpu
```

OpenMM Reference 8.6.1.dev-b399af4 supplies the physical energies and
forces. Its ReferenceKernels.cpp harmonic and custom bond kernels call
`ReferenceHarmonicBondIxn::calculateBondIxn` and
`ReferenceCustomBondIxn::calculateBondIxn`. The harmonic coefficient is
twice the Atomiverse coefficient before conversion because OpenMM includes
a factor of one half. The custom polynomial uses displacements in Å.
One eV per particle corresponds to 96.48533212331002 kJ/mol.

The final Frame reverses atom rows and remaps bond indices. Only tag 23
moves, along x in equal steps, so its projected x force vanishes for
ordinary NEB and changes sign for climbing NEB. The endpoints have zero
projected force. The physical virial is the sum of position outer products
with the **unprojected** OpenMM forces in this unwrapped cell. Compare
energies, virials and nonzero force components to 1e−9 relative and
projected zeros to 16 double epsilons. Frozen endpoint forces are exact.

### CUDA band replay

Run both commands above with `--device cuda` to check the same pins.
The device stores each image in a separate slice of the replica slabs.
Bond tiles accumulate FP64 gradients directly and reduce physical energy and
virial by image. Harmonic bonds use the Class2 polynomial with zero cubic
and quartic coefficients, with the Cartesian quadratic for zero rest length.
The first maximum over interior energies selects the climber. Parallel
reductions compute the spacing, tangent norm and normalized projection.
The gradient and coordinates retained for publication precede the trial
move. The two-loop recursion uses one spare ring slot, so failed curvature
tests preserve the complete history. Each update also reduces the inner
product for the next pass. A global maximum sets the displacement scale.
Work per evaluation is O(MB + mMN) for B bonds per image. Device storage
is O(B + mMN), including the shared topology. A conditional graph stops
on the first terminal evaluation, even when a second chunk is queued.

The quartic replay repeats the band with every budget from 1 through 24.
With `--device cuda` it checks each evaluated snapshot against the CPU
using 1e−9 relative tolerance and no absolute allowance for positions,
energy, projected force and physical virial. The climbing index, stop
evaluation and convergence flag must match exactly. The Class2 derivative
uses a fused multiply-add for each displacement term. Rounding the inner
product before adding the quadratic coefficient can change the last bit
of a physical force. Projection can amplify that error when the physical
force lies almost entirely along the path. Keeping the private optimizer
gradient in FP64 also avoids a force-unit conversion before projection.
