/// @file src/cpu/semiempirical/dftb2_workspace_basis.h
/// @brief Prepare occupations and the atomic or shell spin basis.
#pragma once

#include "dftb2_workspace_filling.h"
#include "dftb2_workspace_gamma.h"
#include "dftb2_workspace_state.h"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

inline constexpr const char* kDftbSpinHowto = "; call set_spin(basis_data::kDftbSpinConstantsPbeHa)";

} // namespace ATV::cpu::semiempirical::internal::dftb2

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_basis(const Frame& frame)
{
    const int n = frame.nlocal();
    if (owner->has_hubbard_u() && owner->boundary_ == DftbBoundary::lattice)
        dV.resize(n);
    const auto* species = frame.span(kAtom_atomic_number).data();
    if (owner->multiplicity_ == 1 || !owner->shell_resolved_spin_)
        shells.reset();
    if (owner->onsite_ || !owner->hubbard_correction_.empty())
    {
        if (!onsite)
            onsite.emplace();
        std::span<const DftbOnsiteIntegral> rows;
        if (owner->onsite_)
            rows = *owner->onsite_;
        onsite->prepare({species, static_cast<std::size_t>(n)}, rows, owner->hubbard_correction_,
                        owner->shell_resolved_scc_, owner->multiplicity_ > 1, owner->shell_resolved_spin_);
        mixer.reset(onsite->packed_size(), owner->mix_beta());
    }
    if (owner->multiplicity_ == 1)
    {
        if (owner->electronic_temperature_ > 0 && n > 0 && owner->sk_set_ == DftbSkSet::MioSketch)
        {
            prepare_filling(frame, internal::dftb2::element_row);
        }
        owner->occupations_.reserve((has_d_shell ? 9 : 4) * static_cast<std::size_t>(n));
        if (owner->range_separation_ && n > 0)
            prepare_lc(frame);
        atomic_w.assign(n, 0.0);
        return;
    }
    if (owner->spin_w_ha_.empty())
    {
        throw std::invalid_argument(std::string("DFTB2: an open shell needs spin constants") +
                                    internal::dftb2::kDftbSpinHowto);
    }
    if (owner->electronic_temperature_ > 0)
    {
        std::size_t orbitals = 0;
        for (int a = 0; a < n; ++a)
            orbitals += internal::dftb2::element_row(species[a]).n_ao;
        spin_occupations.resize(2 * orbitals);
        owner->occupations_.reserve(2 * orbitals);
        scaled.reserve(orbitals * orbitals);
    }
    if (!owner->shell_resolved_spin_)
    {
        internal::collapse_spin_w_ev(owner->spin_w_ha_, {species, static_cast<std::size_t>(n)}, atomic_w);
        return;
    }
    // Refill in current row order, retaining all capacity on permutation.
    if (!shells)
        shells.emplace();
    shells->offset.resize(1);
    shells->ao_shell.clear();
    shells->w_ev.clear();
    for (int a = 0; a < n; ++a)
    {
        const int nao = owner->sk_set_ != DftbSkSet::MioSketch ? sk_element(species[a]).n_ao
                                                               : internal::dftb2::element_row(species[a]).n_ao;
        shells->append(species[a], nao, owner->spin_w_ha_);
    }
    owner->last_spin_.reserve(n);
    shell_in.resize(shells->shift.size());
    shell_out.resize(shell_in.size());
    if (owner->sk_set_ == DftbSkSet::MioSketch)
        prepare_gamma(n, static_cast<int>(shells->ao_shell.size()), true);
}

} // namespace ATV::cpu::semiempirical
