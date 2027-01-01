/// @file src/cpu/semiempirical/dftb2_workspace_filling.h
/// @brief Count electrons and construct the restricted density.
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
        if (!owner->k_points_.is_gamma_only() && occupied > 0 && occupied < n)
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
    if (owner->electronic_temperature_ > 0 &&
        (!filling || pairs != occupied || filling->occupations().size() != static_cast<std::size_t>(n)))
    {
        filling.emplace(n, occupied,
                        internal::Gfn1Filling::HartreeWidth{owner->electronic_temperature_ * units::kB_ev_per_k /
                                                            units::kHartreeInEv});
    }
    pairs = occupied;
}

inline void DFTB2::Workspace::restricted_density(int n, int occupied, double to_ha)
{
    if (periodic_filling)
    {
        periodic_filling->set_spectrum(0, {eps.data(), eps.size()});
        periodic_filling->fill(occupied);
        const int active = periodic_filling->active_columns(0);
        eigen->backtransform(H, active);
        periodic_filling->scale_columns(0, H);
        internal::build_density(H, n, active, 2., P);
    }
    else if (filling)
    {
        filling->fill(eps, to_ha);
        eigen->backtransform(H, filling->active_columns());
        filling->density(H, P, false);
    }
    else
    {
        // TD-DFTB consumes the virtual orbitals too.
        const bool occupied_only =
            owner->sk_set_ != DftbSkSet::MioSketch || onsite || solvent || owner->shell_resolved_scc_;
        eigen->backtransform(H, occupied_only ? occupied : n);
        internal::build_density(H, n, occupied, 2., P);
    }
}

} // namespace ATV::cpu::semiempirical
