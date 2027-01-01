/// @file cpu/scf/rys_roots.h
/// @brief Rys quadrature roots and weights — public API for the native
///        Rys-quadrature ERI engine.
///
/// nroots 1..5 use the closed-form rys_root1..5 branches (d-shells, Ltot ≤ 8);
/// nroots 6 through 11 use the iterative quadrature finder (f/g/h
/// shells, Ltot up to 21).
///
/// @see rys_roots.cpp for the closed-form 1..5 dispatcher.
/// @see rys_roots_iterative.h for the iterative nroots-6–11 finder.
/// @see rys_eri.cpp   for the caller (2D-VRR + HRR + primitive loop).
#pragma once

#include "atomiverse/cpu/scf/cart.h"

namespace ATV::cpu::scf::native
{

/// @brief A first derivative raises the quartet degree by one. An n-point
/// rule integrates polynomials in the squared root through degree 2n-1.
constexpr int kRysMaxRoots = (4 * kMaxLOrbital + 1) / 2 + 1;

/// @brief Compute Rys quadrature roots u[i] and weights w[i] for the Boys
///        integrand t^{2m} exp(-x t^2).
///
/// @details The Rys roots are the zeros of orthogonal polynomials with respect
///   to the weight exp(-x t^2) on [0, 1]. They convert the Boys integral
///   evaluation into a discrete sum of products over `nroots` samples, which is
///   the algorithmic foundation of the Rys-quadrature ERI scheme.
///
///   Output `u[i]` stores t_i^2 / (1 - t_i^2), not the raw Rys root t_i.
///
/// @param nroots Number of roots (1..11 supported; sufficient for Ltot ≤ 21,
///        i.e. the (hh|hh) integral class and its first derivative).
/// @param x      Boys parameter T = ρ·|P-Q|² (non-negative).
/// @param u      Output array [nroots] — transformed roots t_i²/(1-t_i²).
/// @param w      Output array [nroots] — quadrature weights.
void rys_roots(int nroots, double x, double* u, double* w);

} // namespace ATV::cpu::scf::native
