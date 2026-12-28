/// @brief Mie potential: mixing and coefficients of every type pair.
#include "atomiverse/potentials/internal/mie_cut.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV::potentials::internal
{
namespace
{
/// Check the arguments of the table.
/// @return Number of types.
std::size_t checked_types(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                          const std::string& mix, const std::array<double, 3>& special)
{
    std::size_t width = 0;
    if (!(cutoff > 0 && std::isfinite(cutoff)) || coeffs.empty())
        throw std::invalid_argument("mie/cut requires a positive finite cutoff and coefficients");
    for (double w : special)
    {
        if (!std::isfinite(w))
            throw std::invalid_argument("mie/cut requires finite special weights");
    }
    if (mix != "geometric" && mix != "arithmetic" && mix != "sixthpower")
        throw std::invalid_argument("mie/cut mix must be geometric, arithmetic or sixthpower");
    for (const auto& [key, v] : coeffs)
    {
        auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("mie/cut requires unique unordered nonnegative type pairs");
        width = std::max(width, static_cast<std::size_t>(std::max(i, j)) + 1);
        if ((v.size() != 4 && v.size() != 5) || !(v[0] >= 0 && v[1] > 0 && v[2] > v[3] && v[3] > 0) ||
            (v.size() == 5 && !(v[4] > 0)) || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument("mie/cut requires finite epsilon >= 0, sigma > 0, n > m > 0 "
                                        "and optional cutoff > 0");
        }
    }
    for (std::size_t i = 0; i < width; ++i)
    {
        if (!coeffs.contains({i, i}))
            throw std::invalid_argument("mie/cut needs a diagonal for every type starting at 0");
    }
    return width;
}
} // namespace

MieCutTable::MieCutTable(double epsilon, double sigma, double n, double m, double cutoff, bool shift,
                         std::array<double, 3> special)
    : MieCutTable({{{0, 0}, {epsilon, sigma, n, m}}}, cutoff, "geometric", shift, special)
{
    width = 0;
}

MieCutTable::MieCutTable(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                         const std::string& mix, bool shift, std::array<double, 3> special)
    : weights(special)
{
    width = checked_types(coeffs, cutoff, mix, special);
    entries.resize(width * width);
    const auto geometric = [](double x, double y) {
        if (x == y || x == 0 || y == 0)
            return std::min(x, y);
        // Keep the product in range and round only one square root.
        int ex = 0;
        int ey = 0;
        const double product = std::frexp(x, &ex) * std::frexp(y, &ey);
        const int power = ex + ey;
        return std::ldexp(std::sqrt(std::ldexp(product, power % 2)), power / 2);
    };
    const auto distance = [&](double x, double y) {
        if (mix == "arithmetic")
            return std::midpoint(x, y);
        if (mix == "sixthpower")
        {
            if (x == y)
                return x;
            const auto [lo, hi] = std::minmax(x, y);
            return hi * std::pow(0.5 * (1 + std::pow(lo / hi, 6)), 1.0 / 6);
        }
        return geometric(x, y);
    };
    const auto radius = [cutoff](const auto& v) { return v.size() == 5 ? v[4] : cutoff; };
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto& x = coeffs.at({i, i});
        for (std::size_t j = i; j < width; ++j)
        {
            auto it = coeffs.find({i, j});
            if (it == coeffs.end())
                it = coeffs.find({j, i});
            double eps = 0;
            double sigma = 0;
            double n = 0;
            double m = 0;
            double gap = 0;
            double rc = 0;
            // Mixing and normalization can underflow even for positive depths.
            bool interacting = false;
            if (it != coeffs.end())
            {
                const auto& v = it->second;
                eps = v[0];
                interacting = eps > 0;
                sigma = v[1];
                n = v[2];
                m = v[3];
                gap = n - m;
                rc = radius(v);
            }
            else
            {
                const auto& y = coeffs.at({j, j});
                interacting = x[0] > 0 && y[0] > 0;
                eps = geometric(x[0], y[0]);
                if (mix == "sixthpower")
                {
                    const auto [lo, hi] = std::minmax(x[1], y[1]);
                    const double r = lo / hi;
                    // Fold the size ratio into the depth one factor at a time.
                    // r^3 alone can underflow even when the mixed depth is finite.
                    eps = eps * r * r * (2 * r / (1 + std::pow(r, 6)));
                }
                sigma = distance(x[1], y[1]);
                n = distance(x[2], y[2]);
                m = distance(x[3], y[3]);
                // Adjacent exponents can round to the same mixed value.
                gap = n - m;
                if (mix == "arithmetic")
                {
                    gap = std::midpoint(x[2] - x[3], y[2] - y[3]);
                }
                else if (mix == "geometric" && gap < 0.01 * n)
                {
                    // Rationalize n-m as n (1 - m²/n²) / (1 + m/n).
                    const double dx = (x[2] - x[3]) / x[2];
                    const double dy = (y[2] - y[3]) / y[2];
                    gap = n * (dx + (x[3] / x[2]) * dy) / (1 + m / n);
                }
                else if (mix == "sixthpower")
                {
                    // Factor a^6-b^6 = (a-b) D(a,b). Scale all D by n^5
                    // so the diagonal gaps survive even when n rounds to m.
                    const auto divided = [](double a, double b) {
                        const double aa = a * a;
                        const double bb = b * b;
                        return (a + b) * (aa * aa + aa * bb + bb * bb);
                    };
                    const auto contribution = [&](const auto& v) {
                        return (v[2] - v[3]) * divided(v[2] / n, v[3] / n);
                    };
                    gap = std::midpoint(contribution(x), contribution(y)) / divided(1, m / n);
                }
                rc = distance(radius(x), radius(y));
            }
            const double prefactor = eps * n * std::exp((m / gap) * std::log1p(gap / m));
            const double scale = prefactor / gap;
            const double a = scale * std::pow(sigma, n);
            const double b = scale * std::pow(sigma, m);
            // Use separate powers only when their coefficients are normal
            // and subtraction loses at most a few digits to the exponent gap.
            Entry e{
                n,
                m,
                gap,
                sigma,
                prefactor,
                rc * rc,
                0,
                a,
                b,
                n * a,
                m * b,
                gap >= 0.01 * n && std::isnormal(a) && std::isnormal(b) && std::isnormal(n * a) && std::isnormal(m * b),
                interacting};
            if (shift)
                e.offset = e.radial(rc, 1).energy;
            if (!(gap > 0 && m > 0 && sigma > 0 && e.rc2 > 0) || !std::isfinite(prefactor) || !std::isfinite(sigma) ||
                !std::isfinite(e.rc2) || !std::isfinite(e.offset))
                throw std::invalid_argument("mie/cut cannot represent derived coefficients");
            entries[i * width + j] = entries[j * width + i] = e;
            max_cutoff = std::max(max_cutoff, rc);
            lj &= n == 12 && m == 6;
        }
    }
}

} // namespace ATV::potentials::internal
