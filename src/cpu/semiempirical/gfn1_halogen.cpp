/// @file src/cpu/semiempirical/gfn1_halogen.cpp
/// @brief Directional halogen bonds in molecular GFN1, Grimme et al., JCTC 13, 1989 (2017).

#include "gfn1_halogen.h"
#include "dftb_molecular_rows.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>

namespace ATV::cpu::semiempirical::internal
{
namespace
{
constexpr double kRangeBohr = 20.;
bool halogen_acceptor(int z) { return z == 7 || z == 8 || z == 15 || z == 16; }

} // namespace

bool has_halogen_bonds(std::span<const int> numbers)
{
    return std::ranges::any_of(numbers, [](int z) { return z == 35 || z == 53; }) &&
           std::ranges::any_of(numbers, halogen_acceptor);
}

// B-X...A. The nearest atom B sets the donor axis at X. Only the X-A
// distance is cut off (20 Bohr). The correction is independent of charge.
double halogen_bonds(const LaunchContext& ctx, const Gfn1System& sys, std::span<std::array<double, 3>> gradient)
{
    const MolecularRows rows(true, ctx.frame, &ctx);
    const auto* list = rows.list();
    if (!list || list->inum != sys.n_at)
        throw std::invalid_argument("GFN1 halogen bonds require a registered full NeighborList");
    double energy = 0;
    for (int x = 0; x < sys.n_at; ++x)
    {
        const auto& donor = *sys.el[x];
        if (donor.cxb == 0.)
            continue;
        if (list->numneigh[x] != sys.n_at - 1)
            throw std::invalid_argument("GFN1 halogen bonds require a full NeighborList spanning the molecule");
        const auto partners = std::span(list->neighbors).subspan(list->firstneigh[x], list->numneigh[x]);
        double nearest = kRangeBohr;
        int b = -1;
        for (int j : partners)
        {
            double delta[3];
            const double r = distance(sys.xyz[j], sys.xyz[x], delta);
            if (r < nearest || (r == nearest && j < b))
            {
                nearest = r;
                b = j;
            }
        }
        if (b < 0)
            continue;
        std::array<double, 3> xb;
        distance(sys.xyz[b], sys.xyz[x], xb.data());
        for (int a : partners)
        {
            if (a == b || !halogen_acceptor(sys.el[a]->z))
                continue;
            std::array<double, 3> xa;
            const double r = distance(sys.xyz[a], sys.xyz[x], xa.data());
            if (r >= kRangeBohr)
                continue;
            const double cosine = std::inner_product(xa.begin(), xa.end(), xb.begin(), 0.) / (r * nearest);
            const double angle = 0.5 * (1. - cosine);
            const double weight = donor.cxb * std::pow(angle, 5);
            const double r0 = 1.3 * (donor.rad + sys.el[a]->rad) * units::kAngstromInBohr;
            const double t = std::pow(r0 / r, 6);
            const double denominator = 1. + t * t;
            const double radial = t * (t - 0.44) / denominator;
            energy += weight * angle * radial;
            if (gradient.empty())
                continue;
            // Differentiate separately with respect to r and cos(B-X-A).
            const double dr = -6 * weight * angle * t * (2 * t * (1 - radial) - 0.44) / (r * denominator);
            const double dc = -3 * weight * radial;
            for (int k = 0; k < 3; ++k)
            {
                const double u = xa[k] / r;
                const double v = xb[k] / nearest;
                const double ga = dr * u + dc * (v - cosine * u) / r;
                const double gb = dc * (u - cosine * v) / nearest;
                gradient[a][k] += ga;
                gradient[b][k] += gb;
                gradient[x][k] -= ga + gb;
            }
        }
    }
    return energy;
}
} // namespace ATV::cpu::semiempirical::internal
