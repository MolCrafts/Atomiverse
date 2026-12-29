#include "atomiverse/cpu/potentials/gb_n.h"
#include "internal/gb_n_tables.h"
#include "internal/gb_obc.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu
{
namespace internal
{
GbNeck::GbNeck(double ri, double rj, double angstrom)
{
    const double limit = ri + rj + 6.8 * angstrom;
    limit_sq = limit * limit;
    auto direction = [angstrom](double target, double screen) {
        const double x = std::clamp(20 * (target / angstrom - 1), 0., 20.);
        const double y = std::clamp(20 * (screen / angstrom - 1), 0., 20.);
        const int col = std::min(19, static_cast<int>(x));
        const int row = std::min(19, static_cast<int>(y));
        const int k = 21 * row + col;
        auto interpolate = [&](const auto& table) {
            return std::lerp(std::lerp(table[k], table[k + 1], x - col),
                             std::lerp(table[k + 21], table[k + 22], x - col), y - row);
        };
        return Direction{angstrom * interpolate(neck_d0), 0.361825 * interpolate(neck_m0) / angstrom};
    };
    ij = direction(ri, rj);
    ji = direction(rj, ri);
}
} // namespace internal

GbN::GbN(std::vector<double> radii, std::vector<double> scales, Mode mode, double cutoff, double solute, double solvent,
         double gamma)
    : model_(std::move(radii), std::move(scales), mode, cutoff, solute, solvent, gamma, "GbN")
{
    if (mode != Mode::NoCutoff && mode != Mode::CutoffPeriodic && mode != Mode::CutoffNonPeriodic)
        throw std::invalid_argument("GbN: select a valid cutoff mode");
}

void GbN::build(const BuildContext& ctx)
{
    internal::ObcWalk::build(*this, "GbN", ctx);
    const double angstrom = ctx.runtime.units.length_from_angstrom(1);
    inv_angstrom_ = 1 / angstrom;
    for (const auto& t : types_)
    {
        if (!(t.radius >= angstrom && t.radius <= 2 * angstrom))
            throw std::invalid_argument("GbN: supply intrinsic radii in [1, 2] angstroms");
        if (!std::isfinite(t.scaled) || !std::isfinite(t.area_energy) || !std::isfinite(k_))
            throw std::invalid_argument("GbN: scaled parameters must be finite");
    }
    offsets_.resize(ctx.frame.nlocal());
    auto radii = model_.radii;
    std::ranges::sort(radii);
    radii.erase(std::ranges::unique(radii).begin(), radii.end());
    stride_ = radii.size();
    radius_ids_.clear();
    for (double radius : model_.radii)
        radius_ids_.push_back(std::ranges::lower_bound(radii, radius) - radii.begin());
    necks_.clear();
    necks_.reserve(stride_ * stride_);
    for (double ri : radii)
    {
        for (double rj : radii)
            necks_.emplace_back(ri, rj, angstrom);
    }
}

void GbN::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<true, true>(*this, ctx); }
} // namespace ATV::cpu
