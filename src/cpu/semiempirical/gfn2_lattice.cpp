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

Gfn2Lattice::Gfn2Lattice(const Box& box)
{
    reciprocal(box);
    waves_.reserve(2 * waves_.size());
    moments_.reserve(2 * moments_.size());
    charge_.reserve(2 * charge_.size());
}

void Gfn2Lattice::update(const LaunchContext& ctx)
{
    list_ = ctx.runtime.md.full_pair_list;
    owners_ = ctx.runtime.md.image_owner;
    n_ = ctx.frame.nlocal();
    xyz_ = {ctx.frame.span(kAtom_x).data(), ctx.frame.span(kAtom_y).data(), ctx.frame.span(kAtom_z).data()};
    if (!list_ || list_->inum != n_ || list_->cutoff < range / units::kAngstromInBohr)
    {
        throw std::runtime_error("GFN2 lattice requires a registered full NeighborList covering 50 Bohr");
    }
    if (ctx.frame.nghost() && (!owners_ || ctx.runtime.md.image_owner_rows != ctx.frame.n_total()))
    {
        throw std::runtime_error("GFN2 lattice needs the single-process image owner map");
    }
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            if (ctx.frame.box.cell()(a, b) != cell_(a, b))
            {
                reciprocal(ctx.frame.box);
                return;
            }
        }
    }
}

void Gfn2Lattice::reciprocal(const Box& box)
{
    cell_ = box.cell();
    waves_.clear();
    constexpr double bohr = units::kAngstromInBohr;
    volume_ = box.volume() * bohr * bohr * bohr;
    // Bound translation indices by face heights, including the corners
    // outside the short-range neighbor sphere.
    const auto translations = [&](double radius, std::vector<Triple>& output) {
        output.clear();
        std::array<int, 3> limit{};
        for (int d = 0; d < 3; ++d)
        {
            limit[d] = std::max(1, static_cast<int>(std::ceil(radius / (box.face_height(d) * bohr))));
        }
        for (int i = -limit[0]; i <= limit[0]; ++i)
        {
            for (int j = -limit[1]; j <= limit[1]; ++j)
            {
                for (int k = -limit[2]; k <= limit[2]; ++k)
                {
                    const auto r =
                        box.to_cartesian({static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
                    output.push_back({r[0] * bohr, r[1] * bohr, r[2] * bohr});
                }
            }
        }
    };
    translations(0., origins_);
    translations(40., charge_);
    translations(100., moments_);
    // Balance real and reciprocal Gaussian extents, with the short-range
    // correction sphere setting the lower bound on alpha.
    alpha_ = std::max(0.125, std::sqrt(units::pi) / std::cbrt(volume_));
    const double cutoff = 10.5 * alpha_;
    const auto lengths = box.lengths();
    const auto recip = box.recip_cell() * (1 / bohr);
    std::array<int, 3> n{};
    for (int d = 0; d < 3; ++d)
    {
        n[d] = static_cast<int>(std::ceil(cutoff * lengths[d] * bohr / (2 * units::pi)));
    }
    for (int i = 0; i <= n[0]; ++i)
    {
        for (int j = i == 0 ? 0 : -n[1]; j <= n[1]; ++j)
        {
            for (int k = i == 0 && j == 0 ? 1 : -n[2]; k <= n[2]; ++k)
            {
                const auto g = recip * Vec3{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                if (g.norm_squared() <= cutoff * cutoff)
                {
                    waves_.push_back(wave({g[0], g[1], g[2]}, alpha_, volume_));
                }
            }
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal
