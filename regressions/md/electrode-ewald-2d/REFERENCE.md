# Neutral Gaussian electrodes in two periodic dimensions

The reference is D. E. Parry, *Surf. Sci.* **49** (1975) 433–440,
corrected in **54** (1976) 195, with Reed, Lanning and Madden,
*J. Chem. Phys.* **126** (2007) 084704 Gaussian sites. MetalWalls
c8ad175d implements the complement in `coulomb_sr.f90`, the diagonal
in `coulomb_self.f90` and the zero mode in `coulomb_keq0.F90`.
The pin integrates the normal wave number analytically to avoid finite
spacing in the MetalWalls normal quadrature.

From the repository root with mpmath 1.4.1, reproduce the archived numbers
and then run the public client with the installed Python packages.

```bash
set -eo pipefail
D=tools/metalwalls_oracle
C=regressions/md/electrode-ewald-2d
python -B "$D/inputs/literature/electrode_ewald_2d.py" \
  --cases "$D/inputs/literature/electrode_ewald_2d_cases.json" \
  --digits 70 --check-digits 100 --check-shells --check-alpha |
  python -B "$D/pin_electrode_ewald_2d.py" | diff "$C/pins.jsonl" -
python -B "$C/replay.py"
```

Each input contains lengths in Å and rows of x, y, z, width (inverse Å)
and voltage (V). Zero width indicates a point ion with charge (e) in the
last field. The metal Coulomb factor is 8.9875517923e9 × 1.602176634e−9.
The settings list records digits, real and reciprocal shell bounds and
split in inverse Å. The deck independently increases precision, both
bounds and the split, checking successive results to 1e−12 relative
(1e−18 absolute for zeros) before conversion to binary64.

## Gauge and derivatives

For planar area S, use the finite part
\(-2π[z\,\mathrm{erf}(αz)+e^{-α²z²}/(α\sqrt π)]/S\).
Add each nonzero planar Fourier mode with coefficient
\(π\cos(G·ρ)\sum_{±}e^{±gz}\mathrm{erfc}(g/(2α)±αz)/(Sg)\),
where g is the length of G. Sum the real complement
\([\mathrm{erfc}(αr)-\mathrm{erfc}(βr)]/r\) over planar images,
with \(β^{-2}=η_i^{-2}+η_j^{-2}\) and zero inverse width for points.
At the primary self site replace this by \(2(β-α)/\sqrt π\)
for Gaussians or \(-2α/\sqrt π\) for points.

The pin solves the bordered equations directly. The implementation
reflects the normalized all-ones vector onto the last coordinate, then
factors the neutral block by Cholesky. For m sites the factorization
costs O(m³) and each solve O(m²). A fixed geometry reuses the symmetric
pair derivatives and factor. The direct ion sums cost O(n(m+n)(R+G))
for n ions, R translations and G modes. Opposite wave vectors share
one evaluation. The planar virial differentiates area and reciprocal
length at fixed fractional phase. Normal components use unwrapped z.
The pin checks all six strains (xx, yy, zz, xy, xz, yz) by centered
affine differentiation of Ω with a new charge solve at each deformation.
Stationarity cancels the charge derivative because the potential error
is constant and the charge variations sum to zero.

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
