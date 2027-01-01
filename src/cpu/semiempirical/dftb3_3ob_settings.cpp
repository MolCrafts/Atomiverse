#include "dftb3_3ob_sampling.h"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_third_order(DftbThirdOrder order)
{
    if (order != DftbThirdOrder::full && order != DftbThirdOrder::diagonal)
        throw std::invalid_argument("DFTB3: select full or diagonal third order");
    if (order == DftbThirdOrder::diagonal && sk_set_ != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB3: diagonal third order requires ThreeOb");
    if (order != third_order_)
    {
        third_order_ = order;
        workspace_.reset();
    }
}

void DFTB3::set_k_points(Sampling sampling)
{
    if (const auto* list = std::get_if<ATV::electronic::KPointList>(&sampling);
        list && std::ranges::any_of(list->weights, [](double weight) { return weight < 0.; }))
    {
        throw std::invalid_argument("DFTB3: occupation weights must be nonnegative");
    }
    const bool beyond = internal::beyond_gamma(cpu::electronic::sample_kpoints(sampling));
    if (beyond && (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb))
        throw std::invalid_argument("DFTB3: k points beyond Gamma require a ThreeOb lattice");
    sampling_ = std::move(sampling);
    mesh_ = beyond;
    workspace_.reset();
}

AccReal DFTB3::neighbor_cutoff() const
{
    if (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb)
        return 0.;
    static const double reach = [] {
        double radius = internal::Dftb3Lattice::ewald_cutoff;
        for (const auto& a : basis_data::kDftb3obElements)
        {
            for (const auto& b : basis_data::kDftb3obElements)
                radius = std::max(radius, internal::Dftb3Scc::screening_cutoff(a.hubbard_u, b.hubbard_u));
        }
        return std::max(radius * units::kBohrInAngstrom, internal::DftbImages::bond_cutoff());
    }();
    return reach;
}

std::span<const GhostField> DFTB3::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr GhostField fields[]{
        GhostField::read_stable(kAtom_tag, "DFTB3"), GhostField::read_each_step(kAtom_x, "DFTB3"),
        GhostField::read_each_step(kAtom_y, "DFTB3"), GhostField::read_each_step(kAtom_z, "DFTB3")};
    return fields;
}
} // namespace ATV::cpu::semiempirical
