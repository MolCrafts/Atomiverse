#include "atomiverse/cpu/potentials/bond_nanotube_stretch.h"
#include "atomiverse/core/units.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
BondNanotubeStretch::BondNanotubeStretch(const std::vector<Row>& rows)
    : BondHarmonic(std::vector<double>(rows.size()), std::vector<double>(rows.size()))
{
    if (rows.empty())
        throw std::invalid_argument("BondNanotubeStretch: supply at least one coefficient row");
    for (std::size_t t = 0; t < rows.size(); ++t)
    {
        if (const auto* custom = std::get_if<std::pair<double, double>>(&rows[t]))
        {
            const auto [k, length] = *custom;
            if (!std::isfinite(k) || k <= 0)
                throw std::invalid_argument("BondNanotubeStretch: K must be finite and positive");
            K_[t] = k;
            r0_[t] = length;
        }
        else
        {
            const auto [n, m, length] = std::get<std::tuple<int, int, double>>(rows[t]);
            if (n < 0 || m < 0 || (n == 0 && m == 0))
                throw std::invalid_argument("BondNanotubeStretch: n and m must be nonnegative and not both zero");
            // Zhigilei, Wei and Srivastava, Phys. Rev. B 71, 165417 (2005).
            const double a = n;
            const double b = m;
            const double radius = 1.421 * std::sqrt(3 * (a * a + a * b + b * b)) / (2 * std::numbers::pi);
            carbon_.emplace_back(t, 86.64 + 100.56 * radius);
            r0_[t] = length;
        }
        if (!std::isfinite(r0_[t]) || r0_[t] <= 0)
            throw std::invalid_argument("BondNanotubeStretch: r0 must be finite and positive");
    }
}

void BondNanotubeStretch::build(const BuildContext& ctx)
{
    if (!carbon_.empty())
    {
        constexpr auto metal = units::PhysicalUnits::from_style(units::Style::metal);
        const double scale = units::convert(1., metal.force(), ctx.runtime.units.physical().force());
        for (const auto& [type, rigidity] : carbon_)
        {
            // E = A r0 strain² / 2 = K (r - r0)². Always start from the physical rigidity.
            K_[type] = (0.5 * rigidity * scale) / r0_[type];
            if (!std::isfinite(K_[type]) || K_[type] <= 0)
                throw std::invalid_argument("BondNanotubeStretch: stiffness outside the range of run units");
        }
    }
    BondHarmonic::build(ctx);
}
} // namespace ATV::cpu
