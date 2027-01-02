/// @file src/cpu/semiempirical/gfn1_neighbors.cpp
/// @brief GFN1 molecular and periodic neighbor requirements.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_halogen.h"
#include "gfn1_workspace.h"

#include <algorithm>
#include <limits>

namespace ATV::cpu::semiempirical
{
using ATV::electronic::internal::kPairRangeBohr;

namespace
{
double cell_reach(const Frame& frame)
{
    // Every displacement has an image in the centred parallelepiped.
    // Include its farthest corner and pad for the strict CSR cutoff.
    double radius = 0.;
    for (double j : {-0.5, 0.5})
    {
        for (double k : {-0.5, 0.5})
            radius = std::max(radius, frame.box.to_cartesian({0.5, j, k}).norm());
    }
    return radius * (1 + 16 * std::numeric_limits<StorageReal>::epsilon());
}
} // namespace

const NeighborConsumer* GFN1::as_neighbor_consumer() const
{
    return solvation_ || boundary_ == DftbBoundary::lattice || (work_ && work_->halogen_bonds) ? this : nullptr;
}

void GFN1::prepare_neighbor_cell(const Frame& frame) const
{
    if (boundary_ != DftbBoundary::lattice)
        return;
    const double length = work_ ? work_->length : 1.;
    lattice_reach_ = std::max(kPairRangeBohr / units::kAngstromInBohr / length, cell_reach(frame));
}

std::optional<double> GFN1::native_neighbor_cutoff_(Frame& frame) const
{
    if (boundary_ == DftbBoundary::lattice)
    {
        // single_point registers its list before build, also in non-electronic units.
        double reach = cell_reach(frame);
        if (units::needs_conversion(frame, "electronic"))
        {
            const auto from =
                units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
            reach = units::convert(reach, from.length(), units::PhysicalUnits::from_style("electronic").length());
        }
        return std::max(kPairRangeBohr / units::kAngstromInBohr, reach);
    }
    if (frame.nlocal() < 1)
        return std::nullopt;
    const auto numbers = std::span(frame.span(kAtom_atomic_number).data(), frame.nlocal());
    if (!solvation_ && !internal::has_halogen_bonds(numbers))
        return std::nullopt;
    const cpu::internal::OpenPositions open(frame);
    return molecular_cutoff_(frame, "GFN1");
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
