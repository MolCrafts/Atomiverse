/// @file cpu/electronic/k_points.h
/// @brief The points that a k-point sampling stands for.
#pragma once

#include <variant>
#include <vector>

#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::electronic
{

/// @brief One sampled k-point: fractional coordinates and quadrature weight.
struct KPoint
{
    double frac[3] = {0, 0, 0}; ///< κ, fractional reciprocal coordinates.
    double weight = 1.0;        ///< Σ w = 1 over the sampled set.
};

/// @brief The points of a regular mesh, canonicalized to (−1/2, 1/2].
///
/// \(\kappa_d=(2r-N_d-1)/(2N_d)\), \(r=1\ldots N_d\): an even axis has no Γ
/// (N = 2 → ±1/4) unless the mesh is centred, \(\kappa_d=r/N_d\).
/// Explicit offsets s replace that origin with s/(2N) on each axis.
/// @param sampling Mesh, centering or offsets, and whether to keep one point of each
///        pair ±k with the weight of both.
/// @return Fractional reciprocal coordinates with weights that sum to 1.
/// @throws std::invalid_argument for invalid dimensions, offsets or centering.
std::vector<KPoint> sample_kpoints(const ATV::electronic::MonkhorstPack& sampling);

/// @brief The points of an explicit list, in its order.
/// @param list Finite points and one finite weight each, with a nonzero total.
/// @return The points with weights that sum to 1.
/// @throws std::invalid_argument for any other list.
std::vector<KPoint> sample_kpoints(const ATV::electronic::KPointList& list);

/// @brief The points of either kind of sampling.
std::vector<KPoint> sample_kpoints(
    const std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>& sampling);

} // namespace ATV::cpu::electronic
