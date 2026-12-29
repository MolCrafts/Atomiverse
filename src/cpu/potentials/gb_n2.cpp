#include "atomiverse/cpu/potentials/gb_n2.h"
#include "internal/gb_n2.h"
#include "internal/gb_obc.h"

namespace ATV::cpu
{
GbN2::GbN2(std::vector<double> radii, std::vector<double> scales, std::vector<double> alpha, std::vector<double> beta,
           std::vector<double> gamma, Mode mode, std::optional<double> cutoff, double solute, double solvent, bool ace)
    : model_{mode, cutoff, solute, solvent, ace}
{
    if (mode != Mode::NoCutoff && mode != Mode::CutoffNonPeriodic && mode != Mode::CutoffPeriodic)
        throw std::invalid_argument("GbN2: unknown cutoff mode");
    if ((mode == Mode::NoCutoff) == cutoff.has_value() || (cutoff && (!std::isfinite(*cutoff) || *cutoff <= 0)))
        throw std::invalid_argument("GbN2: supply a positive finite cutoff only for cutoff modes");
    if (!std::isfinite(solute) || solute <= 0 || !std::isfinite(solvent) || solvent <= 0)
        throw std::invalid_argument("GbN2: supply finite positive dielectrics");
    model_.dielectric_difference = 1 / solvent - 1 / solute;
    for (const auto* column : {&radii, &scales, &alpha, &beta, &gamma})
    {
        if (column->empty() || column->size() != radii.size() ||
            !std::ranges::all_of(*column, [](double v) { return std::isfinite(v); }))
            throw std::invalid_argument("GbN2: supply a finite radius, screen, alpha, beta and gamma for each type");
    }
    types_.reserve(radii.size());
    for (size_t i = 0; i < radii.size(); ++i)
        types_.push_back({radii[i], scales[i], alpha[i], beta[i], gamma[i]});
}

std::vector<double> GbN2::parameters(double Type::* field) const
{
    std::vector<double> values(types_.size());
    std::ranges::transform(types_, values.begin(), field);
    return values;
}

void GbN2::build(const BuildContext& ctx)
{
    const auto& u = ctx.runtime.units;
    nm_ = u.length_from_angstrom(10);
    const double kj = 1000 / (units::avogadro * u.physical().energy().scale);

    std::vector<double> grid;
    for (auto& a : types_)
    {
        if (a.radius < u.length_from_angstrom(1) || a.radius > u.length_from_angstrom(2))
            throw std::invalid_argument("GbN2: intrinsic radius must be in [0.1, 0.2] nm");
        a.offset = a.radius - 0.0195141 * nm_;
        a.scaled = a.screen * a.offset;
        const double surface = a.radius / nm_ + 0.14;
        a.area_energy = model_.ace ? 28.3919551 * kj * surface * surface : 0;
        grid.push_back(a.radius);
    }
    std::ranges::sort(grid);
    grid.erase(std::ranges::unique(grid).begin(), grid.end());
    for (auto& a : types_)
        a.grid = std::ranges::lower_bound(grid, a.radius) - grid.begin();
    width_ = grid.size();
    necks_.resize(width_ * width_);
    for (double& r : grid)
        r = std::clamp(200 * (r / nm_ - 0.1), 0., 20.);
    // Use the last interval at its right endpoint for a radius of 2 Å.
    auto neck = [&](double x, double y) {
        const int i = std::min(static_cast<int>(x), 19);
        const int j = std::min(static_cast<int>(y), 19);
        const int p = i + 21 * j;
        auto interpolate = [&](const auto& table) {
            return std::lerp(std::lerp(table[p], table[p + 1], x - i), std::lerp(table[p + 21], table[p + 22], x - i),
                             y - j);
        };
        return Neck{interpolate(internal::neck_d0) * (nm_ / 10),
                    interpolate(internal::neck_m0) * (0.826836 * 10 / nm_)};
    };
    for (size_t i = 0; i < width_; ++i)
    {
        for (size_t j = 0; j <= i; ++j)
        {
            const Neck ij = neck(grid[i], grid[j]);
            const Neck ji = neck(grid[j], grid[i]);
            necks_[i * width_ + j] = {ij, ji};
            necks_[j * width_ + i] = {ji, ij};
        }
    }
    internal::ObcWalk::build(*this, "GbN2", ctx);
}

// Nguyen, Roe & Simmerling, JCTC 9 (2013) 2020–2034. Add the neck
// independently of sphere overlap. The reverse pass returns -dI/dr.
template <bool derivative>
std::array<double, 2> GbN2::screening(const Type& a, const Type& b, double r) const
{
    auto volume = [r](double offset, double scaled) {
        // step(0) = 1. For a negative screen at U = a, L = r - b > a,
        // so the lower bound is inactive even though the integral is nonzero.
        if (scaled < 0 && offset == r + scaled)
            offset = 0;
        return potentials::internal::obc_screen<derivative, true>(offset, scaled, r);
    };
    double ij = volume(a.offset, b.scaled);
    double ji = volume(b.offset, a.scaled);
    if (r <= a.radius + b.radius + 0.68 * nm_)
    {
        const auto& pair = necks_[a.grid * width_ + b.grid];
        auto term = [&](const Neck& n) {
            const double x = (r - n.center) / nm_;
            const double x2 = x * x;
            const double x4 = x2 * x2;
            const double inv = 1 / (1 + x2 * (100 + 300000 * x4));
            if constexpr (derivative)
                return n.amplitude * inv * inv * x * (200 + 1800000 * x4) / nm_;
            return n.amplitude * inv;
        };
        ij += term(pair.ij);
        ji += term(pair.ji);
    }
    return {ij, ji};
}

potentials::internal::ObcRadius GbN2::radius(const Type& a, double sum)
{
    const double psi = a.offset * sum;
    const double t = std::tanh(psi * (a.alpha + psi * (a.gamma * psi - a.beta)));
    const double slope = a.alpha + psi * (3 * a.gamma * psi - 2 * a.beta);
    const double born = 1 / (1 / a.offset - t / a.radius);
    return {born, born * born * a.offset * (1 - t * t) * slope / a.radius};
}

void GbN2::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<true>(*this, ctx); }
} // namespace ATV::cpu
