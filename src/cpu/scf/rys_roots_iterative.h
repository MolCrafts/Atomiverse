/// @file cpu/scf/rys_roots_iterative.h
/// @brief Iterative Rys-quadrature root finder for nroots 6 through 11
///        (f, g and h orbital shells). The closed-form fits stop at five.
///
/// Algorithm:
///   1. Compute the Boys-like "gamma incomplete" moments
///        fmt_ints[m] = F_m(x),  m = 0 .. 2*nroots
///      via `gamma_inc_like` — a power-series expansion for small T and
///      the erf-form plus upward recurrence for large T.
///   2. Build, by modified Gram-Schmidt orthogonalization over those
///      moments, the coefficient matrix `cs` of the discrete orthogonal
///      (Rys) polynomials up to degree nroots (`R_dsmit`).
///   3. Extract the nroots roots of the degree-nroots Rys polynomial as
///      the eigenvalues of its companion matrix via a Hessenberg-QR
///      iteration (`_CINT_polynomial_roots` / `_hessenberg_qr`), with an
///      `R_dnode` Newton/bisection polish fallback.
///   4. Convert each polynomial root `r` to the Rys convention u = r / (1 - r),
///      and recover the weight from the orthonormal-polynomial sum
///        w = 1 / (1/F_0 + sum_{j>=1} P_j(r)^2).
///
/// Use Jacobi/Wheeler through x=11. Above it use ordinary Boys moments
/// with the Schmidt procedure above for 6–9 roots and Wheeler in the
/// monomial basis for 10–11 roots.
/// Tests check Boys moments through order 2*nroots-1.
///
/// @see rys_roots.cpp for the closed-form nroots-1..5 dispatcher.
#pragma once

#include "atomiverse/cpu/scf/rys_roots.h"

namespace ATV::cpu::scf::native
{

/// @brief Compute Rys quadrature roots and weights for nroots 6 through 11
///        via the iterative Wheeler and Schmidt schemes.
///
/// @details Counterpart of the closed-form `rys_root1..5`
///   branches when the Rys order exceeds 5. The output convention is
///   identical to `native::rys_roots`: `u[i]` stores the transformed root t_i^2
///   / (1 - t_i^2), `w[i]` the associated quadrature weight. Callers must size
///   `u` and `w` for at least `nroots` entries.
///
/// @param nroots Number of Rys roots; must be 6 through 11. Other values are
///        a programming error (the closed-form path covers 1..5).
/// @param x      Boys parameter T = rho * |P-Q|^2, dimensionless,
///        non-negative. Any T >= 0 is accepted; the SMALLX / LARGEX
///        analytic shortcuts in `rys_roots()` are applied before this
///        function is reached, so it sees only the intermediate range.
/// @param u      Output array [nroots] — transformed roots
///        t_i^2 / (1 - t_i^2).
/// @param w      Output array [nroots] — quadrature weights.
/// @return 0 on success; non-zero if the Schmidt orthogonalization or
///         the companion-matrix eigensolve failed to converge (the caller
///         treats a non-zero return as fatal).
int rys_roots_iterative(int nroots, double x, double* u, double* w);

} // namespace ATV::cpu::scf::native
