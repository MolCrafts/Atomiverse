/// @file cpu/gpw/internal/product_collint.h
/// @brief Product collocate / integrate on UniformGrid.
///
/// Algorithm: expand (r−ra)^{la}(r−rb)^{lb} into powers of (r−rp), form cxyz,
/// precompute pol[dir][l][i] = (r−rp)^l exp(−p(r−rp)²) with exp recurrence,
/// contract cxyz→grid (collocate) or the transpose (integrate).
///
/// Geometry batching (same p, ra, rb, pc): many cartesian products from one
/// shell pair share pol; collocate sums their weighted cxyz then contracts
/// once; integrate builds a monom table once and contracts each product's
/// alphas. Portable SIMD on the z-fast axis.
///
/// Callers own product-list / P-scatter in multigrid.cpp.
#pragma once

#include "atomiverse/cpu/gpw/internal/multigrid.h"

namespace ATV::cpu::gpw::internal
{

/// Prepare all fixed windows through radius [Bohr] and this worker's polynomial scratch.
void prepare_collint(const UniformGrid& grid, double radius);

/// Upper root of |c| r^l exp(-alpha r²) = eps, or zero below threshold.
double gaussian_tail_radius(double c, double alpha, int l, double eps);
/// Fixed support of all angular products in a primitive pair.
double shell_product_radius(const GridProduct& product, int la, int lb, double eps);

/// @brief Collocate a geometry-matched product group: one pol, summed cxyz.
/// @param prods   Contiguous products sharing p, ra, rb, pc (la/lb may differ).
/// @param weights Per-product density weight (length n); 0-skips allowed.
/// @param n       Group size.
/// @param mag     Window magnitude for the whole group (e.g. max|w|).
void collint_collocate_group(const UniformGrid& grid, const GridProduct* prods, const double* weights, int n,
                             double mag, double eps, double* rho, double fixed_radius = -1);

/// @brief Same as collint_collocate_group but products selected by index list
///        (avoids copying GridProduct into a temp buffer).
void collint_collocate_group_idx(const UniformGrid& grid, const GridProduct* prods_base, const int* idx,
                                 const double* weights, int n, double mag, double eps, double* rho);

/// @brief Integrate a geometry-matched product group: one monom table.
/// @param out_acc Per-product ∫ V·shape (length n); zero when screened.
void collint_integrate_group(const UniformGrid& grid, const GridProduct* prods, int n, double mag, double eps,
                             const double* V, double* out_acc, double fixed_radius = -1);

} // namespace ATV::cpu::gpw::internal
