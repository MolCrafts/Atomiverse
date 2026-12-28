/// @file cpu/planewave/internal/occupied_overlap.h
/// @brief Overlaps between plane-wave states at neighbouring k-points.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"

#include <array>
#include <complex>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief \(M_{mn}=\sum_{\mathbf G}c^*_m(\mathbf G)\,
///        c'_n(\mathbf G+\boldsymbol\Delta)\).
///
/// \(\boldsymbol\Delta\) is the reciprocal vector by which k+b exceeds the ket
/// point (periodic gauge). Modes outside the ket sphere contribute zero.
/// @param bra G-sphere of the bra.
/// @param bra_coefficients n_occ × bra.count(), one band after the other.
/// @param ket G-sphere of the ket.
/// @param ket_coefficients n_occ × ket.count(), one band after the other.
/// @param n_occ Number of bands.
/// @param shift Δ in reciprocal lattice units.
/// @return n_occ × n_occ matrix.
/// @throws std::invalid_argument when a coefficient array has another size.
linalg::CplxMatrix occupied_overlap(const GVectorList& bra, const std::vector<std::complex<AccReal>>& bra_coefficients,
                                    const GVectorList& ket, const std::vector<std::complex<AccReal>>& ket_coefficients,
                                    int n_occ, const std::array<int, 3>& shift);

} // namespace ATV::cpu::pw::internal
