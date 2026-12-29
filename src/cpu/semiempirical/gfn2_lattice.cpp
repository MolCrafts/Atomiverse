#include "gfn2_lattice.h"
#include <cmath>
#include <stdexcept>
namespace ATV::cpu::semiempirical::internal
{
// Reciprocal hemisphere, so that each weight includes both signs.
// w3 follows from the Gaussian integral representation of r^-3.
// At fixed fractional coordinates d(w3)/dε = w GG^T - w3 I.
Wave Gfn2Lattice::wave(Triple g, double alpha, double volume)
{
    const double k2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    const double x = k2 / (4 * alpha * alpha);
    const double pref = 4 * units::pi / volume;
    const double w = 2 * pref * std::exp(-x) / k2;
    return {g, w, -pref * std::expint(-x), w * (2 / k2 + 0.5 / (alpha * alpha))};
}

Gfn2Lattice::Gfn2Lattice(const LaunchContext& ctx)
    : list_(ctx.runtime.md.full_pair_list), owners_(ctx.runtime.md.image_owner), n_(ctx.frame.nlocal()),
      xyz_{ctx.frame.span(kAtom_x).data(), ctx.frame.span(kAtom_y).data(), ctx.frame.span(kAtom_z).data()}
{
    if (!list_ || list_->inum != n_ || list_->cutoff < range / units::kAngstromInBohr)
        throw std::runtime_error("GFN2 lattice requires a registered full NeighborList covering 100 Bohr");
    if (ctx.frame.nghost() && (!owners_ || ctx.runtime.md.image_owner_rows != ctx.frame.n_total()))
        throw std::runtime_error("GFN2 lattice needs the single-process image owner map");
    const auto& box = ctx.frame.box;
    constexpr double bohr = units::kAngstromInBohr;
    volume_ = box.volume() * bohr * bohr * bohr;
    // Balance real and reciprocal Gaussian extents, with the short-range
    // correction sphere setting the lower bound on alpha.
    alpha_ = std::max(0.15, std::sqrt(units::pi) / std::cbrt(volume_));
    const double cutoff = 12 * alpha_;
    const auto lengths = box.lengths();
    const auto recip = box.recip_cell() * (1 / bohr);
    std::array<int, 3> n{};
    for (int d = 0; d < 3; ++d)
        n[d] = static_cast<int>(std::ceil(cutoff * lengths[d] * bohr / (2 * units::pi)));
    for (int i = 0; i <= n[0]; ++i)
        for (int j = i == 0 ? 0 : -n[1]; j <= n[1]; ++j)
            for (int k = i == 0 && j == 0 ? 1 : -n[2]; k <= n[2]; ++k)
            {
                const auto g = recip * Vec3{double(i), double(j), double(k)};
                if (g.norm_squared() <= cutoff * cutoff)
                    waves_.push_back(wave({g[0], g[1], g[2]}, alpha_, volume_));
            }
}
} // namespace ATV::cpu::semiempirical::internal
