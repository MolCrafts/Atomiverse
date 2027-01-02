/// @file src/cpu/semiempirical/dftb2_3ob_lattice.cpp
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"

#include "dftb0_lattice.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical
{
AccReal DFTB2::neighbor_cutoff() const
{
    const double d3_cutoff = d3() && d3()->periodic ? d3()->cutoff : 0.;
    if (boundary_ == DftbBoundary::lattice && onsite_)
    {
        const auto& softest =
            *std::ranges::min_element(basis_data::kDftbElements, {}, &basis_data::DftbElementRow::hubbard_u);
        return std::max({internal::Dftb0Lattice::cutoff(), ewald_cutoff_,
                         internal::GammaLattice::short_range_cutoff(softest.hubbard_u)});
    }
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::lattice)
        return d3_cutoff;
    // The driver asks before the species are known. Bound every ordered pair.
    static const double reach = [] {
        const auto& softest =
            *std::ranges::min_element(basis_data::kDftb3obElements, {}, &basis_data::Dftb3obElement::hubbard_u);
        return std::max(internal::DftbImages::bond_cutoff(),
                        internal::GammaLattice::short_range_cutoff(softest.hubbard_u * units::kHartreeInEv));
    }();
    return std::max({reach, ewald_cutoff_, d3_cutoff});
}

double internal::DftbImages::snapshot_reach(double cutoff, double extent)
{
    // CellList rounds ceil(reach / bin_width - 1e-12). At a cell face the
    // negative image at exactly one bin width can be two bins away. Cover
    // that rounding and coordinate error only in the candidate search.
    const double roundoff = 16 * std::numeric_limits<StorageReal>::epsilon() * std::max(cutoff, extent);
    return cutoff + 1e-12 * cutoff + roundoff;
}

double internal::DftbImages::bond_cutoff()
{
    static const double reach = [] {
        double range = 0.;
        for (const auto& p : basis_data::kDftb3obPairs)
        {
            range =
                std::max(range, units::kBohrInAngstrom * std::max(p.rep_cutoff, internal::sk_cutoff_3ob(p.z_a, p.z_b)));
        }
        return range;
    }();
    return reach;
}

std::span<const GhostField> DFTB2::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr GhostField fields[]{
        GhostField::read_stable(kAtom_tag, "DFTB2"), GhostField::read_each_step(kAtom_x, "DFTB2"),
        GhostField::read_each_step(kAtom_y, "DFTB2"), GhostField::read_each_step(kAtom_z, "DFTB2")};
    const bool tags = (sk_set_ == DftbSkSet::ThreeOb || onsite_) && boundary_ == DftbBoundary::lattice;
    return std::span{fields}.subspan(tags ? 0 : 1);
}

namespace internal
{
DftbImages::DftbImages(const LaunchContext& ctx, double cutoff, double length_scale)
    : box_(ctx.frame.box), list_(ctx.runtime.md.full_pair_list), owner_(ctx.runtime.md.image_owner),
      local_(ctx.frame.nlocal()), scale_(length_scale), x_(ctx.frame.span(kAtom_x)), y_(ctx.frame.span(kAtom_y)),
      z_(ctx.frame.span(kAtom_z))
{
    if (!list_ || !(list_->cutoff >= cutoff) || list_->inum != local_)
        throw std::runtime_error("DFTB: register a full NeighborList covering the interaction cutoff");
    if (ctx.frame.nghost() > 0)
    {
        if (!owner_ || ctx.runtime.md.image_owner_rows != ctx.frame.n_total())
            throw std::runtime_error("DFTB needs image owners on one rank");
        for (int row = local_; row < ctx.frame.n_total(); ++row)
        {
            if (owner_[row] < 0 || owner_[row] >= local_)
                throw std::runtime_error("DFTB: periodic image has no local owner");
        }
    }
}
} // namespace internal
} // namespace ATV::cpu::semiempirical
