# Spherical linearized Poisson–Boltzmann reaction

The reference is the separated Green function of an isolated spherical cavity.
In the interior the potential solves Poisson's equation with point sources.
Outside it solves the homogeneous screened equation and decays at infinity.
Potential and normal dielectric displacement are continuous at the interface.
See NIST DLMF [10.47](https://dlmf.nist.gov/10.47),
[10.51](https://dlmf.nist.gov/10.51) and [14.18](https://dlmf.nist.gov/14.18).

For radius a, center c, relative permittivities i and o, set u = (r−c)/a
and x = κa. In units of the direct multipole at the surface, the interior
radial solution is s^(-l−1) + b_l s^l with s = |u| near the boundary.
The exterior is A_l k_l(xs), where k_l is proportional to
K_(l+1/2)(x)/√x at s = 1. Matching at s = 1 gives

    1 + b_l = A_l k_l(x)
    i [−(l+1) + l b_l] = o A_l x k'_l(x)
    D_l = x k'_l(x)/k_l(x)
    b_l = [i(l+1) + o D_l] / [i l − o D_l]

At x = 0 the exterior basis is s^(-l−1) and D_l = −(l+1).
For two positions u and v, the reaction kernel is the sum of
b_l (|u||v|)^l P_l(cos θ) through the retained degree. At the origin
only the constant survives and the linear term b_1 u·v retains its gradient.
The energy is K/(2ia) times the charge-weighted double sum including self.
A centered charge q gives K q² [1/(o(1+x)) − 1/i]/(2a) and zero force.
K in metal units is 8.9875517923e9 × 1.602176634e−19 / 1e−10 eV Å/e².

## Independent pin and replay

From this directory with mpmath 1.4.1, then with Atomiverse and molpy installed, run

```sh
python pin_analytic.py --input cases.json --dps 80 --order 96 --check-order 128 --production-order 48 > reference.jsonl
python compare.py
```

Each row in the input contains charge in e and three offsets from c in Å.
The generator uses mpmath's functions/bessel.py (besselk),
functions/orthogonal.py (legendre) and calculus/differentiation.py (diff).
It differentiates the exterior function and the full scalar energy in
physical coordinates, checks both boundary equations per mode and continuity
as o approaches i, then forms the six virial entries from the pinned forces.
The virial is Σ(r−c)⊗F in xx, yy, zz, xy, xz, yz order, at fixed radius.
The published values are rounded to binary64.

All |u| are below 0.6. Degrees 48 and 128 must agree with degree 96 to
1e−12 relative for each nonzero observable. Both public calls at degree 48
must match degree 96 within 1e−8 relative for energy, every force and each
virial entry. Zeros are exact, from central symmetry or unscreened matched
permittivities. As a negative control change t_0 to 1.1x in a scratch build.
The screened center energy must fail.

## Moment evaluation

The implementation uses D_l = −(l+1) − t_l, with t_0 = x and
t_l = x²/(2l−1+t_(l−1)). The addition theorem separates the pair sum into
normalized regular solid harmonics H_lm, with H_00 = 1. For m ≥ 0 use

    H_mm = √((2m−1)/(2m)) (u_x + i_complex u_y) H_(m−1,m−1)
    H_lm = [(2l−1) u_z H_(l−1,m) − √((l−1)²−m²) |u|² H_(l−2,m)] / √(l²−m²)

Absent predecessors are zero. Form M_lm = Σ q H_lm, then sum
b_l |M_lm|² with multiplicity two for m > 0 (conjugate partners).
The prefactor is K/(2ia). The second sweep contracts Cartesian product-rule
derivatives with b_l conjugate(M_lm), taking the real part with the same
multiplicity and multiplying by −Kq/(ia²). Differentiation cancels the
half even for self interactions. Both sweeps take O(N(L+1)²) work.
Moment storage is O(T(L+1)²) for T threads in addition to the driver force buffers.
