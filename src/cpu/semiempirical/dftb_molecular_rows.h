#pragma once

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include <algorithm>
#include <cmath>
#include <optional>

namespace ATV::cpu::semiempirical::internal
{
// The molecular Coulomb terms need every atom, even beyond the SK cutoffs.
// Share one full list on unwrapped positions, separate from periodic images.
class MolecularRows
{
  public:
    MolecularRows(bool needed, const Frame& frame, const LaunchContext* mounted, double minimum_reach = 0.)
        : context_(mounted)
    {
        if (!needed || mounted)
            return;
        const int n = frame.nlocal();
        Frame positions(n);
        positions.box = Box{};
        double diameter2 = 0.;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto* column = frame.span(key).data();
            if (!std::all_of(column, column + n, [](StorageReal value) { return std::isfinite(value); }))
                throw std::invalid_argument("DFTB: non-finite molecular coordinate");
            std::copy_n(column, n, positions.span(key).data());
            const auto [lo, hi] = std::minmax_element(column, column + n);
            const double span = static_cast<double>(*hi) - *lo;
            diameter2 += span * span;
        }
        // Open-shell DFTB3 can share these rows with a longer D3 cutoff in Frame units.
        provider_.emplace(std::max(std::sqrt(diameter2) * 1.001 + .01, minimum_reach), .01);
        snapshot_.emplace(positions, *provider_);
        context_ = &local_.emplace(snapshot_->context());
    }

    [[nodiscard]] const LaunchContext* context() const { return context_; }
    [[nodiscard]] const PairList* list() const { return context_ ? context_->runtime.md.full_pair_list : nullptr; }

  private:
    std::optional<NeighborList<>> provider_;
    std::optional<FramePairs> snapshot_;
    std::optional<LaunchContext> local_;
    const LaunchContext* context_;
};
} // namespace ATV::cpu::semiempirical::internal
