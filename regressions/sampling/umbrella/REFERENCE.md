# sampling/umbrella

These are archived scientific cases. The historical regression runner has been removed.


## Reference — multi-window umbrella + WHAM smoke

### Physics

`U_bias = ½ k (ξ − ξ0)²` with `ξ = |r_i − r_j|` (Torrie & Valleau 1977). The
engine-side path is `HarmonicBias` + `DistanceCV` on Evaluate.

For multi-window reconstruction the regression draws exact Boltzmann samples
of each window bias (true PMF constant ⇒ Gaussian ξ ~ N(ξ0, 1/√k)) and runs a
fixed-point WHAM (Kumar et al. 1992) in-process. The recovered F(ξ) must be
flat with RMSE < 0.3 kBT after mean subtraction.

### Checks

1. Analytic single-window U and F on Evaluate (unit physics).
2. Six overlapping windows (Δξ = 0.4, k = 16) with on-centre energy ≈ 0 via
   public APIs.
3. WHAM flat-PMF RMSE gate.

### Ownership

- Atomiverse owns CV evaluation, bias forces, and sample production.
- WHAM equations and production PMF analysis belong in molpy; this regression
  carries a minimal WHAM only as a scientific smoke gate until molpy ships a
  WHAM solver.


## Reference — angle CV + harmonic umbrella

ξ = ∠ijk [rad]. At a right-angle geometry with window centre θ0 = π/2 and
bias k, energy and force vanish.

- Torrie & Valleau umbrella sampling
- Wilson B-matrix angle gradients

## Periodic harmonic restraints through Evaluate

The external reference is OpenMM 8.6.1.dev-b399af4, revision
`b399af4725573963b46d6c1083fdcf7a37615857`, Reference platform.
The [input deck](../../../tools/openmm_oracle/pin_umbrella.py) prints
[the complete input and output records](openmm.jsonl) with

```sh
python tools/openmm_oracle/pin_umbrella.py --platform Reference --format jsonl
```

For example, the printed `quarter` record gives `"cv": 1.5707963267948966`
and `"virial": [0.0, 0.0, 0.0, 0.0, 0.0, 3.926990816987241]`.
Use Å, radians, eV, eV/Å and eV for distances, angles, energies, forces
and virials respectively. One eV per particle is 96.48533212331002 kJ/mol.
Distance springs acquire a factor of 100 on changing Å⁻² to nm⁻².
Compare each nonzero FP64 component at relative tolerance 1e-9 and
analytic zeros at absolute tolerance 1e-12 in the stated units. Check the
torsion sign on each side of the cut. Retain the tighter analytic checks above.

The standalone public client `umbrella_dihedral.cpp` links to `atomiverse`
with PATH and EVALUATE enabled. Feed one whitespace-separated record per
case, flattening the JSON fields in this order

```text
count k center tags[5] cell[3][3] positions[5][3]
```

The three cell vectors are columns of the lattice matrix. The tuple uses
the first `count` tags. Each record returns two lines, one in original row
order and one after reversing the rows on the same driver. Each line gives
the retained CV, retained bias energy, Frame energy, five force triples in
input tag order and the six Frame virials (xx yy zz xy xz yz). Both energies
must equal the recorded energy. Spectators and total force must vanish.

### External method and virtual work

In [OpenMM Reference](https://github.com/openmm/openmm/tree/b399af4725573963b46d6c1083fdcf7a37615857/platforms/reference/src),
`ReferenceKernels.cpp` initializes and executes the custom bond, angle and
torsion kernels with Lepton expressions. The three corresponding
`SimTKReference/ReferenceCustom*Ixn.cpp` implementations of
`calculateBondIxn()` use the displacements in `ReferenceForce.cpp` and
angle conventions in `ReferenceBondIxn.cpp`. All forces use periodic
boundaries. Group 0 reports the coordinate alone as an energy expression.
Group 1 supplies only the quadratic energy and its Cartesian forces.

For a homogeneous displacement δR_b = ε R_a, virtual work gives
W_ab = −∂U/∂ε = Σ (R_i−R_j)_a F_ib, with j the second atom. The pin
contracts the known unwrapped deck with OpenMM forces because State does
not expose a per-restraint virial. Zero torque implies W_ab = W_ba.
The deck uses the lower triangle to avoid cancellation in near-planar yz.
The implementation uses the triangle with smaller sum of absolute terms
for each shear. In the tilted cell the last endpoint is displaced by one
lattice vector except in `tilted_trans_subtraction`, where translating D
would round its coordinates. In `chain` the final offset from j spans more than half the
cell along x, so it must be obtained by adding the last two imaged bonds.

### Specialization and closed forms

Set d = ξ − ξ₀, U = k d²/2 and F_i = −k d g_i, where g_i = ∂ξ/∂R_i.
For distance the gradients are opposite unit vectors. At separation 2
along +x from i to j, k = 2 and centre 3, U = 1, F_ix = −2,
F_jx = 2 and W_xx = 4. For angle, differentiating acos of the normalized
dot product gives g_i = (cos θ â − b̂)/(|a| sin θ) for vertex-to-end legs
a and b. Exchange a and b for g_k and use g_j = −g_i − g_k.
With legs x̂ and ŷ and k d = 1, F_iy = F_kx = 1 and W_xy = 1.

Near a straight angle, use θ = atan2(|a × b|, a · b). For each component
xy − uv of the cross product, set p = round(uv) and add fma(−u, v, p)
to fma(x, y, −p). The correction cancels the rounding residual exactly
when xy = uv. For a = (1.1, 1.3, 1.5) Å and b = −a, θ = π and the
collinear convention gives zero forces. For a nonzero cross product,
its unit normal n gives the equivalent gradient (a × n)/|a|² without
dividing by the sine of a rounded angle.

For forward imaged bonds u, v, w, let m = u × v, n = v × w and L = |v|.
Differentiating the oriented angle about v gives

```text
g1 = −L m / |m|²                 g4 = L n / |n|²
s  = (−(u·v) g1 + (w·v) g4) / L²
g2 = s − g1                      g3 = −s − g4
W  = −u ⊗ F1 + v ⊗ (F3 + F4) + w ⊗ F4
```

These derivatives stay finite for noncollinear planar tuples. Use the
principal torsion in (−π, π] directly, with no wrapping of d. For `quarter`,
g1 = −ẑ and g4 = −ŷ, so W_yz = kπ/2. With the last atom at (1,−1,−h),
h positive, φ = −π + atan(h) and W_yz = k d h²/(1+h²). Computing W_zy
avoids subtracting two terms of order k d to recover this small value.

The built-in kernels use constant storage and work per tuple between
row changes. Revalidation scans local tags once per revision to detect
duplicates even when the index retains only the first occurrence.
The dense CV interface additionally clears three entries per local atom.

### CUDA replay

Compile the same client as a CUDA translation unit to select
`cuda::Evaluate` and `cuda::bias::HarmonicBias`. Pass the same CPU CV
objects and deck. Compare both row orders against OpenMM and each other
using the component tolerances above.

One block owns a restraint. At setup and on a cached tag mismatch the
block scans owned rows in parallel, claiming each selected slot by atomic
compare-and-swap. Missing and duplicate matches invalidate the tuple.
The scan costs O(nlocal) work with constant storage. Otherwise the block
checks only the selected rows. A single lane evaluates the same imaged
geometry, signed gradients and virtual work as the CPU in FP64. It adds
forces through the Frame force codec and forms stress before quantization.
Each restraint costs constant work between remaps and needs no reduction.

### Python replay

With the PATH, EVALUATE and MD bindings installed, run
`python regressions/sampling/umbrella/umbrella_python.py` from the repository
root. Each case runs through Evaluate and zero-step MD with both row orders.
The JSON lines give the same output vector as the standalone client above.
For centered windows the analytic energy, forces and virial vanish, including
the distance case where OpenMM prints roundoff from unit conversion.
Replacing either branch case energy by the energy of a displacement wrapped
to (−π, π] must fail the comparison.

The Python window copies the concrete CV once at construction. Its native
component uses the same tag lookup, compact gradients and force moments as
the C++ client. The OpenMM Reference comparators are the
`ReferenceCalcCustom{Bond,Angle,Torsion}ForceKernel` implementations in
`platforms/reference/src/ReferenceKernels.cpp` and their `calculateBondIxn`
routines in `platforms/reference/src/SimTKReference/ReferenceCustom*Ixn.cpp`.

The two `tilted_trans` tuples use dyadic coordinates with B at the origin
and D = C − 3A/2 before the lattice translation. OpenMM Reference
(`ReferenceBondIxn::getDihedralAngleBetweenThreeVectors`) negates the
angle only for a strictly negative triple product. Both endpoints give
+π. Any homogeneous strain preserves planarity, so all six virials are
analytic zeros even though the raw records contain roundoff. The paired
`tilted_branch` cases displace D along z by ±2⁻⁵ or ±2⁻¹² Å and put the
center across the cut. The previous normal-cross calculation returned
−π for `tilted_trans_31`, changing the energy by 10.995574287564278 eV.

For CPU bias, (n1 × n2) · v = |v|² u · (v × w) for the successive imaged
bonds u, v, w. Use the latter determinant times |v|/(|n1||n2|) as the
sine in atan2. For each bond take the sum of its original and imaged
1-norms. If the determinant magnitude is within 16 machine epsilons
times the product of these scales, recompute it from the endpoints.
Recover the integer translation from the difference between the raw
and selected bonds in fractional coordinates. Expand each component of
Rᵢ₊₁ − Rᵢ − Hn with TwoSum and split products with FMA before forming
the determinant. The leading nonzero part gives the sign. An empty
expansion gives +0. The filter selects extra precision only and the
work and storage are constant per torsion.

In `tilted_trans_subtraction` all four stored points satisfy x = y + z.
Subtracting C from D rounds the x component. OpenMM Reference
8.6.1.dev-b399af4 gives +π and 6.978011747499565 eV for k = 2 eV/rad²
and center 0.5 rad. Increasing D.x by one representable step makes
the determinant negative, while decreasing it makes it positive.

For an angle, apply the same filter to the length of the cross product
of the two imaged legs, using the product of their two scales. Recompute
all three determinants from expanded legs before normalizing an uncertain
normal. This costs constant work and distinguishes a straight line from
a bend hidden by rounded bond differences. For t = 2⁻⁵³ the legs
(1 − t, 1, 0) and −3(1 − t, 1, 0) give exactly zero force by the
collinear convention, including when the first endpoint is one cell away.
