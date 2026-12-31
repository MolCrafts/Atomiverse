/// @file cpu/multiscale/internal/midpoint_correction.h
/// @brief Midpoint reconstruction on a coarse slab with periodic y and z.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Face midpoint interpolation from symmetric pairs H and nearest pairs L.
enum class MidpointRule
{
    Product, ///< H_i H_j.
    Cross    ///< H_i L_j + L_i H_j - L_i L_j.
};

/// @brief Additional harmonic potential for edges and face diagonals at spacing two.
/// All quantities use reduced lattice units. Each instance owns its evaluation workspace.
class MidpointCorrection
{
  public:
    /// @param beta Solid fractions [1] in [1e-5, 1] for 1 to 136 successive x layers.
    /// @param ny Coarse nodes along y, in [2, 12].
    /// @param nz Coarse nodes along z, in [2, 12].
    /// @param weights One to five signed weights [1] for symmetric pairs, nearest first.
    ///                The absolute sum is at most two and the sum must be within 1e-12 of one.
    /// @param rule Interpolation on face diagonals. Edges always use the full symmetric pairs.
    /// @throws std::invalid_argument For invalid dimensions, fractions, weights or rule.
    MidpointCorrection(std::span<const double> beta, int ny, int nz, std::span<const double> weights,
                       MidpointRule rule = MidpointRule::Product);

    /// @brief Evaluate the correction alone, with z varying fastest, then y, then x.
    /// @param displacement One displacement [length] per node on all beta.size()+1 planes.
    /// @param force Separate span receiving the negative gradient [force] only on success.
    /// @return Additional potential energy [energy].
    /// @throws std::invalid_argument For a size mismatch, overlapping spans, nonfinite input or numerical overflow.
    [[nodiscard]] double evaluate(std::span<const Vec3> displacement, std::span<Vec3> force);

  private:
    struct Term
    {
        int offset;
        double coefficient;
    };
    struct Stencil
    {
        int step = 0;
        std::vector<Term> terms;
    };

    double diagonals(std::span<const Vec3> u, const Stencil& second, int n, int a, int b, int axis, int j,
                     double weight);
    double plane(std::span<const Vec3> u, int x, int axis, double weight);

    MidpointRule rule_;
    std::array<std::vector<Stencil>, 3> axes_;
    std::vector<double> beta_;
    std::vector<std::array<double, 3>> midpoint_, reaction_;
    std::vector<Vec3> result_;
};

} // namespace ATV::cpu::multiscale::internal
