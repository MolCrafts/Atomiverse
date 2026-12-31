/// @file cpu/multiscale/internal/whitney_patch.h
/// @brief Minimum Whitney norm on a selected set of triangles.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/defect_mesh.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Closed fixes the artificial boundary to zero. Open frees those edges.
/// Both choices keep the physical boundary fixed to zero.
enum class PatchBoundary
{
    Closed,
    Open
};

struct WhitneyEdge
{
    int edge;     ///< Canonical edge row in the original mesh.
    double value; ///< Oriented integral [Burgers periods].
};

struct WhitneyPatch
{
    std::vector<WhitneyEdge> edges;       ///< Sparse field ordered by edge row.
    long double cost{}, lower{}, upper{}; ///< Minimum and bounds in units of 2^cost_exponent [Burgers periods squared].
    int cost_exponent{};                  ///< Zero whenever all three values fit in the normal long double range.
};

/// @brief Minimize the squared Whitney norm integrated over the selected triangles.
/// @param mesh Validated planar triangulation.
/// @param faces Distinct face rows in the original mesh, at least one.
/// @param curl One oriented circulation per selected face, in the same order [Burgers periods].
/// A closed component requires zero net curl. A single opposite-signed owner may equal the
/// rounded compensated sum of its counterparts. Its rounding error is included in both bounds.
/// @param boundary Treatment of edges shared with unselected triangles.
/// @throws std::invalid_argument For invalid, incompatible or numerically unresolved data.
[[nodiscard]] WhitneyPatch whitney_patch(const DefectMesh& mesh, std::span<const int> faces,
                                         std::span<const double> curl, PatchBoundary boundary);

} // namespace ATV::cpu::multiscale::internal
