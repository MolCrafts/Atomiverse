# Conducting periodic joint charge and dipole reference

Run from the source root with Python 3.12.16 and mpmath 1.4.1.

```sh
python -B tools/metalwalls_oracle/inputs/literature/joint_ewald.py --dps 60 --splits 0.30 0.40
```

The [printed records](pins.jsonl) use metal units (Å, e, eV) with
C = 8.9875517923e9 × 1.602176634e−9 eV Å/e². Each row gives the full
charge, moment, force and virial vectors, applied work, electrostatic
energy and their sum Ω. The order is cation, anion, bottom, top. Virials
are compression positive in xx, yy, zz, xy, xz, yz order.

The E5 coordinates and conducting boundary come from the
[MetalWalls case](../constant-potential/REFERENCE.md). In a 10 × 10 × 20 Å
box, the four sites lie on the z axis at 8, 12, 2, 18 Å. The ion charges
are +1 and −1 with polarizabilities 1 and 1.5 Å³. The bottom and top
Gaussian sites have η = 2 Å⁻¹ and applied potentials 0 and 1 V.
The image deck shifts ion 1 by one x period. The bare deck sets both
polarizabilities to zero. The offset deck uses (2,3,8), (3,4,10),
(1,2,2), (4,1,18) Å and changes the anion charge to −0.5 e.

## Independent closed form

For displacement r use the conducting periodic Green function

\[
G=\sum_R {\operatorname{erfc}(\beta|r+R|)\over |r+R|}
+{4\pi\over V}\sum_{k\ne0}{e^{-k^2/(4\beta^2)}\cos(k\cdot r)\over k^2}
-{\pi\over V\beta^2}.
\]

Subtract the corresponding real image sum at γ = η/√m for m > 0
electrode sites in a pair. Omit the origin at self, adding the regular
limit 2(γ−β)/√π and Hessian 4(β³−γ³)I/(3√π), with γ = 0 for points.
The scalar pair contribution divided by C is

\[
q_i q_j G+(q_j\mu_i-q_i\mu_j)\cdot\nabla G-
\mu_i^T(\nabla^2G)\mu_j.
\]

Use half weight on self. For two active dipoles, correct the free-space
gradient and Hessian on each nonzero image by replacing the bare radial
coefficients −1/r³ and 3/r⁵ with −(1−exp(−z))/r³ and
3(1−(1+z)exp(−z))/r⁵, where z = (0.39 r)³/√(αᵢαⱼ).
Add C Σ |μ|²/(2α) and work −ΨᵀQ. The archived minimum-image field
iteration is not a reference for this boundary.

The script samples the quadratic at unit vectors and their sums and solves
the charge-bordered equations by arbitrary-precision LU. It differentiates
the real energy by complex step and the reciprocal structure factor under
position and cell changes. The offset records independently check force
on the first ion along x and xy virial by re-minimizing at ±1e−7 Å
displacement and ±1e−7 shear. The real radius is 25 Å, the reciprocal
sphere k² < 200β². Both splits agree within 1e−12 absolute on physical
outputs. Use 1e−8 relative per nonzero component and 1e−12 absolute on
net charge and symmetry zeros. Axial reflection in x and y forces
transverse forces, transverse moments and shear virials to zero in the
collinear decks. Inactive moments vanish identically.

The implementation eliminates the first electrode charge by neutrality.
This cancels the uniform background. For d unknowns and K half-space
modes, panels of real and imaginary coefficients of
S = Σ(q + i k·μ) exp(i k·r) add the reciprocal Hessian by symmetric
rank updates in O(K d²). Cholesky costs O(d³) and storage is O(d² + K + N).
The stationary constraint removes response terms from forces and virials.
Real images use the third radial derivative and reciprocal strain changes
both the weight and k·μ at fixed fractional positions.
