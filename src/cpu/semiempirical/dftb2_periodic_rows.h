/// @file src/cpu/semiempirical/dftb2_periodic_rows.h
/// @brief Full image rows shared by DFTB2 lattice and dispersion sums.
#pragma once

#include <optional>
#include <stdexcept>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
// Both sums borrow the same list. A standalone snapshot owns the wrapped
// positions and their images until the last dispersion derivative is read.
class PeriodicRows
{
  public:
    PeriodicRows(const NeighborConsumer& method, const Frame& frame, double extent, const LaunchContext* mounted)
        : reach_(method.neighbor_cutoff()), context_(mounted)
    {
        if (reach_ == 0.)
            return;
        if (!mounted)
        {
            snapshot_.emplace(frame, internal::DftbImages::snapshot_reach(reach_, extent), NeighborListMode::Full);
            context_ = &local_.emplace(snapshot_->context());
            return;
        }
        // ScopedFrame converts coordinates but the list retains the parent's length unit.
        const auto& runtime = mounted->runtime;
        const auto* parent = runtime.exec.inherited_units;
        reach_ = method.cutoff_conversion(parent ? *parent : runtime.units)(reach_);
        const auto* list = runtime.md.full_pair_list;
        if (!list || !(list->cutoff >= reach_))
            throw std::runtime_error("DFTB2 requires a full NeighborList covering its cutoff");
    }
    [[nodiscard]] const LaunchContext* context() const { return context_; }
    [[nodiscard]] double reach() const { return reach_; }

  private:
    double reach_;
    const LaunchContext* context_;
    std::optional<FramePairs> snapshot_;
    std::optional<LaunchContext> local_;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
