# Native XC parity oracle

The test-only adapter calls genuine libxc through `xc_gga_exc_vxc` and
`xc_lda_exc_vxc`. Production kernels do not link libxc. Dependency selection
belongs to build configuration; tests contain no version gates or skips.
The original `XCvsLibxc` density points and absolute/relative 1e-12 bounds
remain unchanged.

LYP is qualified against libxc 7.0.0. An actually executed libxc 7.1.2 call
loses about 6.5e-12 relative accuracy in the beta potential at densities
(1e-6,1e-8) and equal sigma entries 0.01,0.1,1. The new upstream helper
reconstructs small spin powers as `1+expm1(p*log1p(z))`; its cancellation
is visible in both values and derivatives. Independent 90-digit evaluation
of the official symbolic LYP energy supports the native and 7.0.0 results.
That high-precision calculation is a diagnosis, not an external oracle or
a source of regression pins. The native kernel uses direct density ratios
for spin fractions and their derivatives, preserving the same functional,
spin floor and energy conventions.

The 2026-10-25 diagnosis ran the unchanged `XCvsLibxc` battery against
PySCF-bundled libxc 7.0.0 and Homebrew libxc 7.1.2. With
sigma_aa = sigma_ab = sigma_bb = 0.01, 0.1 and 1.0, the beta potential was:

| sigma | libxc 7.0.0 | libxc 7.1.2 | 90-digit symbolic derivative |
| --- | ---: | ---: | ---: |
| 0.01 | 9.5415919508346363 | 9.5415919507723252 | 9.5415919508344597 |
| 0.1 | 95.464578041955633 | 95.464578041332558 | 95.464578041953984 |
| 1.0 | 954.69443895316556 | 954.69443894693609 | 954.69443895314923 |

The native kernel passes all 120 comparisons against 7.0.0 (maximum scaled
error 1.77e-14); against 7.1.2 these three entries fail (6.51e-12). The
90-digit values differentiate the Miehlich LYP energy with mpmath 1.4.1. The
reference expression is the official
[libxc 7.1.2 symbolic LYP source](https://gitlab.com/libxc/libxc/-/raw/7.1.2/python/gga_exc/gga_c_lyp.py);
the inspected
[generated 7.1.2 kernel](https://gitlab.com/libxc/libxc/-/raw/7.1.2/src/maple2c/gga_exc/gga_c_lyp.c)
has SHA256 `38239ef2f216310780dda61bd6c1265fd78d8739c3e52c248eff86f21846be68`.
Its `opz_pow_n_m1_k` helper returns `expm1(p*log1p(z))` but rebuilds the power
by adding 1; for the minority spin fraction 0.019801980198019806 the 11/3
power then differs from the direct power by 4.74e-11 relative.
The 7.1.2 limitation must not be hidden by distorting the native mathematics,
changing points or relaxing the original assertions.

## M06-2X at small kinetic density

For zero gradient and small kinetic density, cancellation in the same-spin
correlation derivative can change even the sign of the total `vtau`.
The table gives the sum of `vtau` from `xc_mgga_exc_vxc` for exchange
450 and correlation 236 in [Libxc 7.2.2](https://gitlab.com/libxc/libxc/-/tree/7.2.2).
Use `XC_UNPOLARIZED` with total inputs `rho = 2n`, `tau = 2t` and
`sigma = lapl = 0` in atomic units. The same derivative applies to both
spin slots. The last column uses 95-digit central differences of the
[Zhao–Truhlar energy](https://doi.org/10.1007/s00214-007-0310-x).

| Per-spin n | Per-spin t | Libxc binary64 | Libxc binary128 | Central difference |
| ---: | ---: | ---: | ---: | ---: |
| 0.0005 | 5e-21 | -755651.1312461925 | -755651.08210871881 | -755651.082108719 |
| 0.05 | 5e-21 | 3.4443316387119189 | -13.953801487797252 | -13.953801487797293 |
| 0.05 | 5e-12 | 20.647190262207967 | 20.647190255353845 | 20.647190255353813 |

Both builds used GCC 13.3.0, `-O1 -ffp-contract=off`, first derivatives,
the default thresholds and Fermi-hole curvature enforcement. The binary128
build promoted Libxc's `double` variables to `__float128` and used the
corresponding libquadmath functions. It kept the original literals and
generated expressions, summed the two results in binary128 and rounded
once to binary64. For example, at n = 0.05 and t = 5e-21, correlation alone
changes from -17.234188057511005 to -34.6323211840201, while exchange
changes by less than 1e-13. The unit test checks both spin derivatives
against the binary128 pins and the central differences at the same scaled
1e-12 tolerance.

## M06-2X near full spin polarization

Use the same binary128 build with `XC_POLARIZED`. Keep the density
threshold at 1e-15 and the spin threshold at binary64 epsilon. With
spin densities (12, n), gradients (6, 0, 0) and (n/2, 0, 0), and kinetic
densities (288, n/2), the minority `vsigma` from 450 plus 236 is

| n | PySCF 2.15.1 / Libxc 7.2.2 binary64 | Libxc 7.2.2 binary128 |
| ---: | ---: | ---: |
| 0 | -7.645780426617604e23 | -6.0055971137640326e23 |
| 1e-15 | 11640022552.609344 | 9142988935.7971191 |

At or below the fractional cutoff, `f_pw_stoll_perp_dev_k` in
`maple2c/mgga_exc/mgga_c_m06l.c` subtracts the majority polarized PW92
reference directly. The difference is of the order of machine epsilon,
so binary64 loses significant digits before the enhancement derivative
multiplies it. The test uses the binary128 column. Retaining the original
binary64 literals matters here. The general spin interpolation evaluates
the majority power with the rounded exponent 4/3, whereas the polarized
limit uses a separately rounded normalization. The kernel evaluates the
difference analytically, including the rounding of the spin stiffness
coefficient and the factor converting the majority radius.
