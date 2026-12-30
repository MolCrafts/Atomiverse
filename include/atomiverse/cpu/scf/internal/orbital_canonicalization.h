/// @file cpu/scf/internal/orbital_canonicalization.h
/// @brief Density-preserving canonicalization of occupied/virtual subspaces.
#pragma once
#include "atomiverse/cpu/scf/dense_matrix.h"
namespace ATV::cpu::scf::internal
{
/// @brief Orient each degenerate subspace along well-resolved AO projections.
/// @param values Sorted orbital energies [Ha].
/// @param[in,out] vectors Eigenvectors in columns, rotated only within degenerate spaces.
/// @param frame AO coefficients of the basis, or null for vectors already in AO coordinates.
void orient_degenerate(const RealVector& values, RealMatrix& vectors, const xt::xtensor<double, 2>* frame = nullptr);

/// @brief Rotate occupied and virtual spaces separately to diagonalize C^T F C.
/// @param F Physical AO Fock [Ha], n x n.
/// @param C Metric-orthonormal MO coefficients [n x m], rotated in place.
/// @param eig Physical orbital energies [Ha], length m, overwritten.
/// @param n_occ Occupied count in this channel [0,m].
/// @return Rotated F_ai block [Ha], shape (m-n_occ) x n_occ.
/// @throws std::invalid_argument for incompatible shapes or occupations.
RealMatrix semicanonicalize(const RealMatrix& F, RealMatrix& C, RealVector& eig, int n_occ);
} // namespace ATV::cpu::scf::internal
