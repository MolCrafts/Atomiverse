/// @file cpu/gpw/internal/gapw_xc.h
/// @brief One-center restricted PBE quadrature on electronic primitive products.
#pragma once

#include <cmath>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/electronic/pbe_parameters.h"

namespace ATV::cpu::gpw::internal
{
// GC_SIMPLE node and radial volume weight, without the solid angle.
inline std::pair<double, double> radial_node(int j, int points)
{
    const double step = std::numbers::pi / (points + 1);
    const double theta = (j + 1) * step;
    const double u = std::cos(theta);
    const double r = (1 + u) / (1 - u);
    return {r, 2 * step * std::sin(theta) * r * r / ((1 - u) * (1 - u))};
}

/// @brief Electronic primitive products before electrostatic profiles are added.
struct GapwProducts
{
    struct Entry
    {
        int pair;
        int radial;
        double gaunt;
        double weight;
    };
    struct Degree
    {
        std::vector<RealHarmonic> harmonics;
        std::vector<std::pair<int, double>> terms;
        std::vector<std::vector<Entry>> angular;
    };
    explicit GapwProducts(std::span<const std::pair<int, double>> shells);
    int count;
    std::vector<Degree> degrees;
};

/// @brief Species tables shared by hard and soft densities and all centers of one kind.
class GapwXc
{
  public:
    // Use the same rounded gradient constants on both sides of the
    // decomposition. mu and beta enter multiplied by the squared gradient.
    static constexpr double gradient_scale_squared = 0.066725 / ATV::electronic::kPbeParameters.beta;
    /// @param products Validated electronic products through twice the largest shell degree.
    /// @param points Gauss-Chebyshev radial grid size.
    GapwXc(const GapwProducts& products, int points);

    /// @brief Evaluate one unsigned branch and its discrete derivative in atomic units.
    /// @param density Spin-summed lower triangle in row order, m = 0,+1,-1,... .
    /// @param potential Matching triangle of the symmetric potential, without multiplicities.
    /// @param scratch Reusable thread-local workspace.
    /// @return Integrated branch energy in Ha.
    double evaluate(std::span<const double> density, std::span<double> potential, std::vector<double>& scratch) const;

  private:
    struct Coupling
    {
        int pair;
        int coefficient;
        double gaunt;
        double weight;
    };
    int pairs_ = 0;
    int modes_ = 0;
    int terms_ = 0;
    std::vector<double> inverse_radius_;
    std::vector<double> weights_;
    std::vector<double> angular_;
    std::vector<double> radial_;
    std::vector<Coupling> couplings_;
};
} // namespace ATV::cpu::gpw::internal
