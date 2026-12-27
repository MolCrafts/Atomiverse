# Neutral Gaussian electrodes in two periodic dimensions

The reference is D. E. Parry, *Surf. Sci.* **49** (1975) 433–440,
corrected in **54** (1976) 195, with Reed, Lanning and Madden,
*J. Chem. Phys.* **126** (2007) 084704 Gaussian sites. MetalWalls
c8ad175d implements the complement in `coulomb_sr.f90`, the diagonal
in `coulomb_self.f90` and the zero mode in `coulomb_keq0.F90`.
The archived values use a separate analytic representation of this Green
function. They require neither an Ewald split nor a normal wave number grid.

Validate the printed records against the input deck, then run the public
client with the installed Python packages.

```bash
set -eo pipefail
C=regressions/md/electrode-ewald-2d
python -B tools/metalwalls_oracle/pin_electrode_ewald_2d.py < "$C/pins.jsonl" |
  diff "$C/pins.jsonl" -
python -B "$C/replay.py"
```

Each input contains lengths in Å and rows of x, y, z, width (inverse Å)
and voltage (V). Zero width indicates a point ion with charge (e) in the
last field. The metal Coulomb factor is 8.9875517923e9 × 1.602176634e−9.

## Analytic reference

Convolving two Gaussian densities adds their inverse squared widths,
\(β^{-2}=η_i^{-2}+η_j^{-2}\), with zero contribution from a point.
Integrating a Gaussian in its scale gives
\(\mathrm{erf}(βr)/r=2\int_0^β e^{-t^2r^2}dt/\sqrt π\).
For a displacement (x,y,z) and area S, Poisson summation along each
period L gives the image factor

\[
P_L(x,t)=\frac{\sqrt π}{Lt}\,
\vartheta_3(πx/L,\exp[-(π/Lt)^2]).
\]

Write \(F=P_{L_x}(x,t)P_{L_y}(y,t)e^{-t^2z^2}\).
The finite part of the pair coefficient, before the Coulomb factor, is

\[
\frac{2}{\sqrt π}\left[
\int_0^β\left(F-\frac{π}{St^2}-δ\right)dt-\frac{π}{Sβ}\right].
\]

Here δ is one only for a point self pair, removing its primary image.
The subtraction removes the small-t divergence. Integrating the planar
constant mode by parts gives Parry’s finite part
\(-2π[z\,\mathrm{erf}(βz)+e^{-β²z²}/(β\sqrt π)]/S\).
For point pairs β tends to infinity. In these decks the shortest retained
point separation is at least 1 Å, so stopping at 12 inverse Å leaves
Gaussian tails below 1e−60 including first derivatives. Keep the explicit
finite-part boundary term at that endpoint.

For reproduction use mpmath 1.4.1 jtheta and Gauss–Legendre quadrature
on intervals from zero to the endpoint, subdividing at powers of two
from 2⁻⁸ through 2³ inside the interval. The settings pairs give decimal
precision and order per interval. Compare (70, 32) with (100, 48) to
1e−12 relative (1e−18 absolute for zeros) before rounding to binary64.

For the resulting matrix K, take its electrode block A and the ion field
b from the mixed block times the fixed ion charges. With R the inverse
of A, d the target voltage vector minus b and q the total ion charge,
neutrality fixes the common offset and charges directly,

\[
c=-\frac{q+\mathbf1^T R d}{\mathbf1^T R\mathbf1},\qquad
Q=R(d+c\mathbf1).
\]

For the full charge vector v, use \(U=v^TKv/2\) and
\(Ω=U-ψ^TQ\) with target voltages ψ. Differentiate at fixed charges.
Stationarity cancels the charge derivative because the potential error
is constant and the charge variations sum to zero. For each image vector
D the negative position and strain derivatives of its Gaussian weight
multiply it by \(2t^2 D_i\) and \(2t^2 D_iD_j\), respectively.
Obtain planar first and second moments from each theta factor as
\(-P'/(2t^2)\) and \((P''+2t^2P)/(4t^4)\), differentiating in displacement.
Mixed moments factorize. Include both area subtractions unchanged for
xx and yy only. Contract with charge products, counting self images
with half weight for strain and zero net position derivative.

## Implementation

The implementation reflects the normalized all-ones vector onto the last coordinate, then
factors the neutral block by Cholesky. For m sites the factorization
costs O(m³) and each solve O(m²). A fixed geometry reuses the symmetric
pair derivatives and factor. The direct ion sums cost O(n(m+n)(R+G))
for n ions, R translations and G modes. Opposite wave vectors share
one evaluation. The planar virial differentiates area and reciprocal
length at fixed fractional phase. Normal components use unwrapped z.

## Acceptance

Compare each A entry (eV/e²), b, offset and achieved potential (V),
Q (e), U, Ω, the three energy terms (electrode, mixed, ionic) and
virials (eV) to 1e−9 relative. Compare every Cartesian force (eV/Å)
to 1e−8 relative. Absolute 1e−12 applies to exact zeros, neutrality
and projected potential error. In capacitor and open, reflections about
the common x and y coordinates forbid planar forces and all shears.
Capacitor has no ionic terms. The replay reverses storage, changes
the split, cutoff, height and planar image, translates the cell contents
and compares a moving step to a fresh solve at the resulting coordinates.

Negative controls remove the primary Gaussian self term (the plates
lose positive definiteness), omit the finite zero mode (A changes), or
apply minimum image in the 300 Å normal dimension (open b changes).
