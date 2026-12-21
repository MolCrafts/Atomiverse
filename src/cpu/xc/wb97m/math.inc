// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2006-2007 M.A.L. Marques
// Copyright (C) 2019 X. Andrade
// Ported from libxc 7.1.2 src/util.h (see MPL-2.0.txt).

#define M_CBRTPI        1.464591887561523263020142527263790391739
#define M_CBRT2         1.259921049894873164767210607278228350570
#define M_CBRT3         1.442249570307408382321638310780109588392

static inline double xc_powi(double x, int n) {
  unsigned m = (n < 0) ? (unsigned)(-n) : (unsigned)n;
  double r = 1.0, b = x;
  while (m) {
    if (m & 1u) r *= b;
    m >>= 1u;
    if (m) b *= b;
  }
  return (n < 0) ? 1.0/r : r;
}

// Rust's static runtime can interpose a hidden weak cbrt with different
// rounding. On glibc use the binary64 alias for that system libm routine,
// which is the implementation used by the PySCF wheel.
static inline double libxc_cbrt(double x) {
#if defined(__GLIBC_PREREQ) && defined(_GNU_SOURCE)
#if __GLIBC_PREREQ(2, 27)
  return ::cbrtf64(x);
#endif
#endif
  return std::cbrt(x);
}

/* x**(p/q) with p/q in lowest terms, q in {1,2,3,4,6}. */
static inline double xc_powr(double x, int p, int q) {
  int neg = (p < 0), a = neg ? -p : p;
  int k = a % q, whole = a / q;
  double root;
  switch (q) {
  case 1:  return xc_powi(x, p);
  case 2:  root = sqrt(x);            break;
  case 3:  root = libxc_cbrt(x);            break;
  case 4:  root = sqrt(sqrt(x));      break;
  case 6:  root = sqrt(libxc_cbrt(x));      break;
  default: return pow(x, (double)p / (double)q);
  }
  /* One root, applied once, and at most one division. */
  if (k == 0)
    return xc_powi(x, neg ? -whole : whole);
  if (k == 1)
    return neg ? 1.0 / (xc_powi(x, whole) * root) : xc_powi(x, whole) * root;
  /* k == q-1: x**(k/q) = x / root */
  return neg ? root / xc_powi(x, whole + 1) : xc_powi(x, whole + 1) / root;
}


#define my_piecewise3(c, x1, x2) ((c) ? (x1) : (x2))
