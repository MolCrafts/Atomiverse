/// @file src/cpu/semiempirical/dftb2_workspace_filling.h
/// @brief Count electrons and prepare thermal occupations for the active basis.
#pragma once

#include "dftb2_workspace_state.h"

#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{

template <class Lookup>
inline void DFTB2::Workspace::prepare_filling(const Frame& frame, Lookup lookup)
{
    int n = 0;
    double electrons = -static_cast<double>(owner->charge_);
    const auto species = frame.span(kAtom_atomic_number);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const auto& element = lookup(species[a]);
        if (n > std::numeric_limits<int>::max() - element.n_ao)
            throw std::runtime_error("DFTB2: orbital count out of range");
        n += element.n_ao;
        electrons += element.n_val;
    }
    if (electrons < 0 || electrons > 2. * n || electrons > std::numeric_limits<int>::max())
        throw std::runtime_error("DFTB2: electron count outside orbital capacity");
    const int occupied = internal::dftb2::resolve_occupancy(electrons, owner->multiplicity_).n_alpha;
    if (occupied > n)
        throw std::runtime_error("DFTB2: alpha electron count exceeds orbital capacity");
    if (owner->electronic_temperature_ > 0 && owner->boundary_ == DftbBoundary::lattice)
    {
        if (!periodic_filling || periodic_filling->bands() != n)
        {
            // At Gamma the Pulay contraction can need every band as the geometry changes.
            if (owner->k_points_.is_gamma_only())
                scaled.reserve(static_cast<std::size_t>(n) * n);
            periodic_filling.emplace(owner->k_points_, n, owner->electronic_temperature_ * units::kB_ev_per_k);
        }
        pairs = occupied;
        if (owner->sk_set_ == DftbSkSet::MioSketch && !owner->k_points_.is_gamma_only() && occupied > 0 && occupied < n)
        {
            trial.prepare(periodic_filling->points().size(), n, frame.nlocal());
        }
        else
        {
            trial = {};
        }
        owner->occupations_.reserve(periodic_filling->occupations().size());
        return;
    }
    if (owner->electronic_temperature_ > 0 && owner->multiplicity_ > 1)
    {
        const auto orbitals = static_cast<std::size_t>(n);
        spin_occupations.resize(2 * orbitals);
        owner->occupations_.reserve(2 * orbitals);
        scaled.reserve(orbitals * orbitals);
    }
    else if (owner->electronic_temperature_ > 0 &&
             (!filling || pairs != occupied || filling->occupations().size() != static_cast<std::size_t>(n)))
    {
        filling.emplace(n, occupied,
                        internal::Gfn1Filling::HartreeWidth{owner->electronic_temperature_ * units::kB_ev_per_k /
                                                            units::kHartreeInEv});
    }
    pairs = occupied;
}

} // namespace ATV::cpu::semiempirical
