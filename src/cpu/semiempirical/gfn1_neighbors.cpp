/// @file src/cpu/semiempirical/gfn1_neighbors.cpp
/// @brief GFN1 molecular and periodic neighbor requirements.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_workspace.h"
#include "gfn_born.h"

#include <algorithm>
#include <limits>

namespace ATV::cpu::semiempirical
{
using ATV::electronic::internal::kPairRangeBohr;

// The molecular reaction field has no distance cutoff. The standalone driver registers a full list
// spanning the bounding box in electronic length units.
void GFN1::prepare_cutoff_(const Frame& frame)
{
    reach_.reset();
    if (!solvation_ || frame.nlocal() < 1)
        return;
    clear_results_();
    reach_ = internal::molecular_cutoff(frame);
}

void GFN1::prepare_neighbor_cell(const Frame& frame) const
{
    if (boundary_ != DftbBoundary::lattice)
        return;
    // Every displacement has an image in the centred parallelepiped.
    // Include its farthest corner and pad for the strict CSR cutoff.
    double radius = 0.;
    for (double j : {-0.5, 0.5})
    {
        for (double k : {-0.5, 0.5})
            radius = std::max(radius, frame.box.to_cartesian({0.5, j, k}).norm());
    }
    const double length = work_ ? work_->length : 1.;
    lattice_reach_ = std::max(kPairRangeBohr / units::kAngstromInBohr / length,
                              radius * (1 + 16 * std::numeric_limits<StorageReal>::epsilon()));
}

std::optional<double> GFN1::native_neighbor_cutoff_() const
{
    if (boundary_ == DftbBoundary::lattice)
        return kPairRangeBohr / units::kAngstromInBohr;
    return reach_;
}

std::span<const GhostField> GFN1::declare_ghosts() const
{
    static constexpr std::array fields{GhostField::read_each_step(kAtom_x, "GFN1"),
                                       GhostField::read_each_step(kAtom_y, "GFN1"),
                                       GhostField::read_each_step(kAtom_z, "GFN1")};
    if (boundary_ != DftbBoundary::lattice)
        return {};
    return fields;
}

void GFN1::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (work_ && work_->lattice && has_input_change(changes, InputChange::Cell))
        work_->lattice->prepare(ctx.frame.box);
}

} // namespace ATV::cpu::semiempirical
