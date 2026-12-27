# Triclinic strain at fixed fractional coordinates

## External energy and force pins

From the repository root, with OpenMM available for the first command and
the matching Atomiverse and molpy packages for the second, run

```sh
python -B tools/openmm_oracle/pin_cell_relax.py tools/openmm_oracle/inputs/triclinic_cell_relax.json > regressions/minimizer/triclinic-cell-relax/openmm.jsonl
python regressions/minimizer/triclinic-cell-relax/check.py
```

Each output line records one prescribed geometry, its parameters, energy
and every force component from OpenMM 8.6.1.dev-b399af4, Reference platform,
revision b399af4725573963b46d6c1083fdcf7a37615857. Lines 1–12 pair the initial
and strained states for xy, xz and yz of either sign. Line 13 is equilibrium.
Lines 14–17 and 18–21 are the uncapped and capped networks at steps 0–3.
For example line 14 gives 346.240383880844 kJ/mol and the first site's force
is (−159.16780897107108, 79.58390448553563, 79.58390448553554) kJ/mol/nm.

In OpenMM's `platforms/reference/src/ReferenceKernels.cpp`,
`ReferenceCalcHarmonicBondForceKernel::execute` supplies the periodic box.
Under `SimTKReference/`, `ReferenceBondForce::calculateForce` loops over bonds,
`ReferenceForce::getDeltaRPeriodic` reduces z, y, x and
`ReferenceHarmonicBondIxn::calculateBondIxn` uses the potential
$k(l-l_0)^2/2$. Use $K=2$ eV/Å², $l_0=2.5$ Å and
$k=200 K\times96.48533212331002$ kJ/mol/nm². All bond lengths are below
half the shortest face height. The integer images are fixed throughout.

## Independent strain and endpoint checks

The deck stores successive lattice vectors as rows of `vectors_A`.
Transpose to get the initial column matrix $H$. Atom rows are in tag order
starting at 1, bond endpoints are zero-based. For each bond take the
corresponding `images` row $n$ and form
$d=r_i-r_j-Hn=H(s_i-s_j-n)$. In the coupled chain the images are
$(1,0,0),(0,0,0),(0,-1,0)$. The isolated planes have zero images and only
an in-plane tilt, so the perpendicular axis stays exactly decoupled.

Under $I+tD$ the length derivative is $d^T D d/l$ with $l=|d|$.
Differentiating the harmonic energy at fixed fractional positions gives

$$
\frac{dU}{dt} = \sum_b 2 K (l_b-l_0) d_b^T D d_b/l_b = -W:D,
\qquad W = -\sum_b 2 K (l_b-l_0) d_b d_b^T/l_b.
$$

The six extensive entries are xx, yy, zz, xy, xz, yz in eV.
Engineering shear has $D_{ab}=D_{ba}=1/2$ and derivative $-W_{ab}$.
Perturbing both entries by $t$ gives $-2W_{ab}$.

To reproduce the prescribed endpoints use $g=\alpha_0 c/(B\det H)$ with
$\alpha_0=1$, $c=1602176.634$ bar per eV/Å³ and $B=c/10$ bar.
Take $gW$ on the diagonal and half that off diagonal, then clip each
entry to ±0.003 for capped and ±0.05 otherwise. Apply $F=I+\epsilon$ on
the left to both $H$ and every Cartesian column. Repeat with the new
virial and volume. The cost is linear in sites and bonds per step.
For each endpoint factor $H'=QR$ with positive diagonal in $R$.
The pin uses the reduced triangular cell $R$ and positions $Q^T r'$.
Rotation preserves all lengths. Rotate forces back by $Q$ and check
Atomiverse in the original axes, including $H'^{-1}r'=s$.

Fresh runs at each budget check initial and reevaluated endpoint observables.
FP64 relative bounds are 1e-8 for each strain derivative and 1e-9 for all
other nonzero components. Structural zeros and inactive rows are exact.
The equilibrium run must stop at iteration one for budgets 5 and 4096.
For the coupled chain, compute the analytic x pressures at endpoints one
and two. Target the second with a tolerance of one quarter of the absolute
difference. Only x is checked. With a budget of 4096 the first stop must
be iteration two, and the geometry and forces must still match pin 16.
The target affects only the verdict, so the same OpenMM pins apply.

The default replay prints CPU results as JSON Lines. Each line includes the
verdict, cell, energy, extensive virial and tag-ordered Cartesian positions,
fractional coordinates and forces. For a build that exposes the optimizer
on CUDA, pass `--device cuda` to check each fresh device run against both
the pins and its CPU counterpart at 1e-9 componentwise relative tolerance.
The comparison script accepts the same option to select the timed engine.

For xy+ the z pressure
is exactly zero. Checking z alone against 1 bar fails at 0.5 and 1 bar
tolerance and passes at 1.5 bar. This changes only the verdict. Controls
reject transposition, right multiplication, doubled shear, reversed sign
and omitted periodic images.

## Matched timing

With both packages installed, run either size. The default repeats the
four-site cell 25 × 25 × 20 times (50,000 atoms). Use three positive
repeat counts along the lattice vectors for a different size. The second
command reproduces the 32,768-atom comparison.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/triclinic-relax/compare.py
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/triclinic-relax/compare.py --repeats 16 16 32
```

Keep the tilts within OpenMM’s reduced periodic box limits.

Each engine evaluates the initial state and the endpoint of one affine
step on the same wrapped chain lattice. OpenMM CPU reuses a Context.
For its virial, sum unwrapped local positions times the site forces per
chain. The omitted translation contributes zero by force balance.
The public Minimize call includes Frame conversion. System construction,
input copies, checks and one warm-up pair are outside the five timed pairs.
