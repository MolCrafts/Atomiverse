// Linear lookup in a uniform table of the tabulated angle.
#include "atomiverse/cpu/potentials/angle_table.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include "atomiverse/cpu/potentials/internal/clamped_spline.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace ATV::cpu
{
namespace
{
constexpr double degrees = 180 / units::pi;

/// Check the samples of one angle type and turn degrees into radians.
/// @param x Angles, 0 to 180 degrees.
/// @param e Energies.
/// @param q Forces per degree.
void use_radians(std::vector<double>& x, const std::vector<double>& e, std::vector<double>& q)
{
    const auto n = x.size();
    if (n < 2 || e.size() != n || q.size() != n || !(std::abs(x.front()) <= 1e-10 && std::abs(x.back() - 180) <= 1e-10))
    {
        throw std::invalid_argument("AngleTable: supply matching samples "
                                    "spanning 0 to 180 degrees");
    }
    // Snap tolerated endpoint offsets before validating the spline intervals.
    x.front() = 0;
    x.back() = 180;
    for (std::size_t i = 0; i < n; ++i)
    {
        x[i] /= degrees;
        q[i] *= degrees;
        if (!std::isfinite(x[i]) || (i && x[i] <= x[i - 1]) || !std::isfinite(e[i]) || !std::isfinite(q[i]))
        {
            throw std::invalid_argument("AngleTable: use finite samples "
                                        "and strictly increasing angles");
        }
    }
}
} // namespace

AngleTable::AngleTable(const std::vector<std::vector<double>>& angles_deg,
                       const std::vector<std::vector<double>>& energies,
                       const std::vector<std::vector<double>>& forces_per_degree, int points,
                       const std::string& interpolation, const std::vector<std::optional<std::array<double, 2>>>& fp)
    : spline_(interpolation == "spline")
{
    const auto types = angles_deg.size();
    if (!types || energies.size() != types || forces_per_degree.size() != types || (!fp.empty() && fp.size() != types))
        throw std::invalid_argument("AngleTable: supply matching rows per angle type");
    if (points < 2 || (!spline_ && interpolation != "linear"))
        throw std::invalid_argument("AngleTable: use linear or spline and at least two lookup points");
    const double step = units::pi / (points - 1);
    step_ = step;
    // Form the fraction first to preserve the exact midpoint on odd grids.
    knots_.resize(points);
    // Each type occupies one contiguous run of cache-line-sized polynomials.
    if (types > intervals_.max_size() / points)
        throw std::length_error("AngleTable: lookup grid too large");
    intervals_.resize(types * points);
    for (int k = 0; k < points; ++k)
        knots_[k] = (static_cast<double>(k) / (points - 1)) * units::pi;
    for (std::size_t t = 0; t < types; ++t)
    {
        auto x = angles_deg[t];
        auto q = forces_per_degree[t];
        const auto& e = energies[t];
        use_radians(x, e, q);
        const auto n = x.size();
        const auto ends = fp.empty() ? std::nullopt : fp[t];
        const auto slopes =
            ends ? std::array{(*ends)[0] * degrees * degrees, (*ends)[1] * degrees * degrees}
                 : std::array{(q[1] - q[0]) / (x[1] - x[0]), (q.back() - q[n - 2]) / (x.back() - x[n - 2])};
        for (std::size_t end = 0; end < slopes.size(); ++end)
        {
            if (!std::isfinite(slopes[end]))
            {
                throw std::invalid_argument("AngleTable: nonfinite force slope for angle type " + std::to_string(t) +
                                            (end == 0 ? " at 0 degrees" : " at 180 degrees"));
            }
        }
        auto de = internal::curvature(x, e, -q.front(), -q.back());
        auto dq = internal::curvature(x, q, slopes[0], slopes[1]);
        std::vector<double> energy(points);
        std::vector<double> force(points);
        std::size_t i = 0;
        for (int k = 0; k < points; ++k)
        {
            std::tie(energy[k], force[k]) = internal::sample_spline(x, e, q, de, dq, knots_[k], i);
        }
        if (spline_)
        {
            de = internal::curvature(knots_, energy, -force.front(), -force.back());
            dq = internal::curvature(knots_, force, slopes[0], slopes[1]);
        }
        auto* grid = intervals_.data() + t * points;
        // A constant final entry avoids cancellation at the straight angle.
        grid[points - 1] = {{e.back()}, {q.back()}};
        for (int k = 0; k < points - 1; ++k)
        {
            // Expand the clamped cubic in the fractional interval coordinate.
            auto coefficients = [&](const auto& y, const auto& d) {
                const double l = spline_ ? d[k] * step * step / 6 : 0;
                const double r = spline_ ? d[k + 1] * step * step / 6 : 0;
                std::array c{y[k], y[k + 1] - y[k] - 2 * l - r, 3 * l, r - l};
                for (double v : c)
                {
                    if (!std::isfinite(v))
                        throw std::invalid_argument("AngleTable: nonfinite spline coefficients");
                }
                return c;
            };
            grid[k] = {coefficients(energy, de), coefficients(force, dq)};
        }
    }
}

void AngleTable::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleTable::launch(const LaunchContext& ctx)
{
    const double inv_step = 1 / step_;
    auto evaluate = [&]<bool Spline> {
        internal::angle_loop(ctx, cache_, intervals_.size() / knots_.size(), "AngleTable",
                             [&]<bool Gradient>(int type, double cosine) {
                                 const auto* grid = intervals_.data() + type * knots_.size();
                                 const double theta = std::acos(cosine);
                                 // Measure from the nearest knot in radians. Scaling theta
                                 // directly can round a nearby angle onto the knot.
                                 // acos is nonnegative, so truncation rounds the shifted
                                 // coordinate down. Select the interval while scaling the
                                 // residual, without a data-dependent branch at its midpoint.
                                 // NOLINTNEXTLINE(bugprone-incorrect-roundings): theta >= 0, and lround would call libm
                                 const int nearest = static_cast<int>(theta * inv_step + 0.5);
                                 const double delta = theta - knots_[nearest];
                                 const int left = delta < 0;
                                 const int i = nearest - left;
                                 const double offset = delta * inv_step;
                                 const double b = offset + left;
                                 auto value = [&](const auto& c) {
                                     if constexpr (Spline)
                                         return c[0] + b * (c[1] + b * (c[2] + b * c[3]));
                                     return c[0] + b * c[1];
                                 };
                                 double a = 0;
                                 if constexpr (Gradient)
                                     a = value(grid[i].force) / std::max(0.001, std::sqrt(1 - cosine * cosine));
                                 return std::pair{value(grid[i].energy), a};
                             });
    };
    if (spline_)
    {
        evaluate.operator()<true>();
    }
    else
    {
        evaluate.operator()<false>();
    }
}

void AngleTable::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
