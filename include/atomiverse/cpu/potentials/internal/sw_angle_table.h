#pragma once

#include "atomiverse/cpu/potentials/internal/angle_grid.h"
#include "atomiverse/potentials/internal/sw_tables.h"
#include <tuple>

namespace ATV::cpu::internal
{
class SWAngleTable
{
    AngleGrid grid_;

  public:
    using Samples = std::tuple<std::vector<double>, std::vector<double>, std::vector<double>, int, std::string,
                               std::optional<std::array<double, 2>>>;
    explicit SWAngleTable(const Samples& samples);

    // U replaces the complete analytic angular factor (Scherer & Andrienko,
    // PCCP 20, 22387, 2018). Q = -dU/dtheta, so dU/dcos(theta) = Q/sin(theta).
    [[nodiscard]] double three_body(double dot, potentials::internal::SWLeg a, potentials::internal::SWLeg b,
                                    potentials::internal::SWAngle::Coefficients* force) const
    {
        const double inv = a.inv * b.inv;
        const double c = std::clamp(dot * inv, -1.0, 1.0);
        const double theta = std::acos(c);
        const double g = a.g * b.g;
        // A linear grid has zero cubic and quadratic terms.
        if (!force)
            return g * grid_.sample<true, false>(0, theta).first;
        const auto [u, q] = grid_.sample<true, true>(0, theta);
        const double energy = g * u;
        const double angular = std::abs(c) < 1 ? g * q / std::sqrt(1 - c * c) : 0;
        *force = {energy * a.radial + c * angular * a.inv * a.inv, energy * b.radial + c * angular * b.inv * b.inv,
                  angular * inv};
        return energy;
    }
};
} // namespace ATV::cpu::internal
