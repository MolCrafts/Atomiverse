/// @file cpu/semiempirical/internal/gfn0_pairs.h
/// @brief Finite-range molecular pairs in the GFN0 Hamiltonian and gradient.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::semiempirical::internal
{

inline constexpr double kGfn0Cutoff = 40.; // Bohr

inline const PairList& require_gfn0_list(const Context& context, double reach)
{
    const auto& md = context.md;
    const auto* list = md.full_pair_list;
    if (!list || !std::isfinite(list->cutoff) || !(list->cutoff >= reach) || !(md.neighbor_skin >= 0) ||
        !std::isfinite(list->cutoff + md.neighbor_skin) || !(list->cutoff + md.neighbor_skin > reach))
    {
        throw std::invalid_argument(
            "GFN0: register a full NeighborList covering 40 Bohr with positive skin or extra reach");
    }
    return *list;
}

// All images of an atom stand for the same molecular partner. The list
// supplies candidates only. Distances use the unwrapped owned rows in Bohr.
class Gfn0Pairs
{
  public:
    using Point = std::array<double, 3>;

    Gfn0Pairs(const LaunchContext& ctx, double reach, std::span<const Point> xyz, std::span<int> seen)
        : list_(require_gfn0_list(ctx.runtime, reach)), owners_(ctx.runtime.md.image_owner),
          total_(ctx.frame.n_total()), xyz_(xyz), seen_(seen)
    {
        const int n = ctx.frame.nlocal();
        const auto size = xyz.size();
        if (size != static_cast<std::size_t>(n) || seen.size() < size || list_.inum != n || list_.n_rows < n ||
            list_.n_rows > total_ || list_.ilist.size() < size ||
            list_.firstneigh.size() < static_cast<std::size_t>(list_.n_rows) ||
            list_.numneigh.size() < static_cast<std::size_t>(list_.n_rows) || list_.total_pairs < 0 ||
            static_cast<std::size_t>(list_.total_pairs) > list_.neighbors.size())
            throw std::invalid_argument("GFN0: provide a full NeighborList for the current frame");
        if (total_ > n && (!owners_ || ctx.runtime.md.image_owner_rows != total_))
            throw std::invalid_argument("GFN0: provide current image owners on one rank");
        std::ranges::fill(seen_, -1);
        for (int ii = 0; ii < n; ++ii)
        {
            const int i = list_.ilist[ii];
            if (i < 0 || i >= n || seen_[i] != -1)
                throw std::invalid_argument("GFN0: invalid full NeighborList centre");
            seen_[i] = i;
            const int offset = list_.firstneigh[i];
            const int count = list_.numneigh[i];
            if (offset < 0 || count < 0 || offset > list_.total_pairs - count)
                throw std::invalid_argument("GFN0: invalid full NeighborList row");
        }
    }

    template <class Visit>
    void for_each(double min_squared, double max_squared, Visit visit) const
    {
        std::ranges::fill(seen_, -1);
        const int n = list_.inum;
        for (int ii = 0; ii < n; ++ii)
        {
            const int i = list_.ilist[ii];
            const int first = list_.firstneigh[i];
            const int end = first + list_.numneigh[i];
            for (int k = first; k < end; ++k)
            {
                const int row = list_.neighbors[k];
                if (row < 0 || row >= total_)
                    throw std::invalid_argument("GFN0: invalid neighbor row");
                const int j = row < n ? row : owners_[row];
                if (j < 0 || j >= n)
                    throw std::invalid_argument("GFN0: invalid image owner");
                if (j >= i || seen_[j] == i)
                    continue;
                seen_[j] = i;
                Point d;
                double r2 = 0;
                for (int axis = 0; axis < 3; ++axis)
                {
                    d[axis] = xyz_[i][axis] - xyz_[j][axis];
                    r2 += d[axis] * d[axis];
                }
                if (r2 >= min_squared && r2 <= max_squared)
                    visit(i, j, d, r2);
            }
        }
    }

    template <class Visit>
    void coordination(Visit visit) const
    {
        for_each(1.e-12, kGfn0Cutoff * kGfn0Cutoff, visit);
    }

  private:
    const PairList& list_;
    const int* owners_;
    int total_;
    std::span<const Point> xyz_;
    std::span<int> seen_;
};

// Error-function count and radial derivative [1/Bohr] of a single bond.
class Gfn0Count
{
  public:
    Gfn0Count(double r, double r0) : scale_(7.5 / r0), t_(scale_ * (r - r0)) {}
    [[nodiscard]] double value() const { return 0.5 * (1. + std::erf(-t_)); }
    [[nodiscard]] double slope() const { return -scale_ * std::exp(-t_ * t_) * std::numbers::inv_sqrtpi; }

  private:
    double scale_, t_;
};
} // namespace ATV::cpu::semiempirical::internal
