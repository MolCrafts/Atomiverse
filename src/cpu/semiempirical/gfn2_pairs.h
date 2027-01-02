/// @file src/cpu/semiempirical/gfn2_pairs.h
/// @brief Distinct molecular GFN2 neighbors and coordination response.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "dftb2_molecular_rows.h"
#include "gfn2_common.h"
#include "xtb_cutoff.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
class Gfn2Pairs
{
    using Grad3 = std::array<double, 3>;
    using Element = basis_data::Gfn2ElementRow;
    std::span<const Grad3> xyz_;
    std::span<const Element* const> elements_;
    std::span<int> partners_;

    [[nodiscard]] std::span<int> row(std::size_t i) const
    {
        const auto width = xyz_.size() - 1;
        return partners_.subspan(i * width, width);
    }

    // Molecular CN' has no finite cutoff. Visit each distinct pair once in
    // both passes, using the same owner rows even after the nested SCC solve.
    template <class Visit>
    void for_each(Visit visit) const
    {
        const auto nat = xyz_.size();
        for (int i = 0; i < static_cast<int>(nat); ++i)
        {
            for (const int j : lower(i))
            {
                Grad3 delta{};
                const double r = internal::distance(xyz_[i], xyz_[j], delta.data());
                visit(i, j, delta, r,
                      elements_[i]->rcov * units::kAngstromInBohr + elements_[j]->rcov * units::kAngstromInBohr);
            }
        }
    }

  public:
    Gfn2Pairs(std::span<const Grad3> xyz, std::span<const Element* const> elements, std::span<int> partners)
        : xyz_(xyz), elements_(elements), partners_(partners)
    {
    }

    // Full coverage guarantees exactly i lower owners. Keep them in provider
    // order at the front of each row for all subsequent energy and force passes.
    [[nodiscard]] std::span<const int> lower(std::size_t i) const { return row(i).first(i); }

    void coordination(const LaunchContext& rows, std::span<int> seen, std::span<const Gfn2Position> positions,
                      const Box& box, double cutoff_scale, double position_scale, std::span<double> cn) const
    {
        dftb2::molecular_partners(rows, partners_, seen, "GFN2");
        for (std::size_t i = 0; i < xyz_.size(); ++i)
            std::ranges::remove_if(row(i), [i](int j) { return static_cast<std::size_t>(j) > i; });
        const double cutoff = rows.runtime.md.full_pair_list->cutoff;
        if (!std::isfinite(cutoff) || cutoff <= 0.)
            throw std::runtime_error("GFN2 requires a finite positive NeighborList cutoff");
        const XtbCutoff reach(cutoff, cutoff_scale);
        std::ranges::fill(cn, 0.);
        for_each([&](int i, int j, const Grad3&, double r, double contact) {
            // A skin entry or a closer periodic copy cannot extend the cutoff.
            if (!reach.contains(positions[i], positions[j], box, position_scale))
                throw std::runtime_error("GFN2: increase the NeighborList cutoff to cover the unwrapped molecule");
            const double count = gfn2::cn_count(r, contact);
            cn[i] += count;
            cn[j] += count;
        });
    }

    // Each pair adds f(r) to both CN' values. Contract their energy slopes
    // directly in O(N²) time with O(1) extra space per pair, without a Jacobian.
    void add_gradient(std::span<const double> dEdcn, std::span<Grad3> g) const
    {
        for_each([&](int i, int j, const Grad3& delta, double r, double contact) {
            if (r < 1e-12)
                return;
            const double weight = (dEdcn[i] + dEdcn[j]) * gfn2::dcn_count_dr(r, contact) / r;
            for (int d = 0; d < 3; ++d)
            {
                g[i][d] += weight * delta[d];
                g[j][d] -= weight * delta[d];
            }
        });
    }
};
} // namespace ATV::cpu::semiempirical::internal
