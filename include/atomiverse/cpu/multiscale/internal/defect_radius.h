/// @file cpu/multiscale/internal/defect_radius.h
/// @brief Certified support for the anti-plane correction of one signed unit dislocation.
#pragma once

#include "atomiverse/cpu/multiscale/internal/defect_overlay.h"
#include "atomiverse/cpu/multiscale/internal/whitney_patch.h"

#include <cstddef>
#include <span>

namespace ATV::cpu::multiscale::internal
{

struct DefectRadius
{
    std::size_t radius{}, probe{}; ///< Selected and last inspected edge-neighbor layers, starting at zero.
    std::size_t selected_faces{}, probed_faces{}; ///< Face counts at those layers.
    long double lower{}, upper{};                 ///< Bounds on the global minimum cost [Burgers periods squared].
    WhitneyPatch selected;                        ///< Closed correction on the selected support.
    int cost_exponent{}; ///< Multiply lower and upper by 2^cost_exponent, independent of selected.
};

/// @brief Find the smallest layer whose exact minimum meets the reaction budget.
/// This bounds the localization error relative to the exact disk minimum for the
/// supplied weights. It excludes solve and rounding errors in the returned edges.
/// @param target Oriented disk on which the correction is computed.
/// @param areas Positive area fractions from one source face, indexed by target face.
/// @param owner Target face containing the source centroid.
/// @param sign Unit charge, +1 or -1.
/// @param budget Positive finite bound on the dual norm of the reaction [Burgers periods].
/// @return Selected correction and the bounds used to certify its radius.
/// @throws std::invalid_argument For invalid or disconnected input or an unresolved certificate.
[[nodiscard]] DefectRadius defect_radius(const DefectMesh& target, std::span<const DefectWeight> areas, int owner,
                                         int sign, double budget);

} // namespace ATV::cpu::multiscale::internal
