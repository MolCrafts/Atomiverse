#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu::internal
{
// Uniform angular knots shared by all rows of a bonded table, or a single SW triple.
class AngleGrid
{
    struct alignas(64) Interval
    {
        std::array<double, 4> energy, force;
    };
    std::vector<Interval> intervals_;
    std::vector<double> knots_;
    double inv_step_;
    bool spline_;

  public:
    AngleGrid(std::size_t types, int points, const std::string& interpolation);
    void fit(std::size_t t, std::vector<double> x, const std::vector<double>& e, std::vector<double> q,
             std::optional<std::array<double, 2>> ends);
    [[nodiscard]] std::size_t types() const { return intervals_.size() / knots_.size(); }
    [[nodiscard]] bool spline() const { return spline_; }

    template <bool Spline, bool Gradient>
    [[nodiscard]] std::pair<double, double> sample(std::size_t type, double theta) const
    {
        // Measure from the nearest knot to preserve exact zeros at knots.
        // NOLINTNEXTLINE(bugprone-incorrect-roundings): theta >= 0, and lround would call libm
        const int nearest = static_cast<int>(theta * inv_step_ + 0.5);
        const double delta = theta - knots_[nearest];
        const int left = delta < 0;
        const auto& interval = intervals_[type * knots_.size() + (nearest - left)];
        const double b = delta * inv_step_ + left;
        auto value = [&](const auto& c) {
            if constexpr (Spline)
                return c[0] + b * (c[1] + b * (c[2] + b * c[3]));
            return c[0] + b * c[1];
        };
        double torque = 0;
        if constexpr (Gradient)
            torque = value(interval.force);
        return {value(interval.energy), torque};
    }
};
} // namespace ATV::cpu::internal
