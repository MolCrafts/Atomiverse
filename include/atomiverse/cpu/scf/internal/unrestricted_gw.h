/// @file cpu/scf/internal/unrestricted_gw.h
/// @brief Spectral G0W0 data retained for the spin-conserving response.
#pragma once

#include <algorithm>
#include <array>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf
{
class SlaterDeterminant;

namespace internal
{
struct IntegralView;

/// Each column is a whitened auxiliary vector. OV columns run over
/// i*v+a, alpha then beta. OO and VV use packed symmetric pairs.
struct UnrestrictedGW
{
    RealMatrix ov;
    std::array<RealMatrix, 2> oo;
    std::array<RealMatrix, 2> vv;
    xt::xtensor<double, 2> qp;
};

/// Lower triangle in row order, with symmetric addressing.
inline int symmetric_pair(int p, int q)
{
    const int hi = std::max(p, q);
    return hi * (hi + 1) / 2 + std::min(p, q);
}

/// Return the finite-width diagonal root seeded at center [Ha].
/// Columns hold the poles and squared residues for each intermediate orbital.
double broadened_quasiparticle(double center, const RealMatrix& poles, const RealMatrix& weights);

/// Exact-exchange reference, direct RPA, no frozen orbitals. Energies in Ha.
UnrestrictedGW unrestricted_gw(const SlaterDeterminant& det, const IntegralView& ints);
} // namespace internal
} // namespace ATV::cpu::scf
