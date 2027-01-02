/// @file src/cpu/semiempirical/dftb2_workspace_species.h
/// @brief Prepare charge sites and refresh the workspace for the current species order.
#pragma once

#include "dftb2_workspace_basis.h"
#include "dftb2_workspace_filling.h"
#include "dftb2_workspace_mixing.h"
#include "dftb2_workspace_predictor.h"
#include "dftb2_workspace_state.h"
#include "dftb_molecular_rows.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_spin(const Frame& frame, bool mounted)
{
    spin_species.clear();
    const auto* numbers = frame.span(kAtom_atomic_number).data();
    has_d_shell = owner->sk_set_ == DftbSkSet::MioSketch &&
                  std::any_of(numbers, numbers + frame.nlocal(), [](int z) { return z == 15 || z == 16; });
    const bool fll = !owner->hubbard_correction_.empty();
    if (has_d_shell && (owner->boundary_ != DftbBoundary::cluster || owner->shell_resolved_scc_ || owner->onsite_ ||
                        fll || (owner->multiplicity_ > 1 && owner->shell_resolved_spin_)))
    {
        throw std::invalid_argument(
            "DFTB2: mio P and S need boundary=cluster, atomic SCC and atomic spin without on-site correction or FLL");
    }
    if (owner->boundary_ == DftbBoundary::cluster && owner->sk_set_ == DftbSkSet::MioSketch)
    {
        reference.clear();
        hubbard.clear();
        charge_offsets.assign(1, 0);
        for (int a = 0; a < frame.nlocal(); ++a)
        {
            const auto& el = owner->range_separation_ ? internal::dftb2::ob2_row(numbers[a])
                                                      : internal::dftb2::element_row(numbers[a]);
            reference.push_back(!owner->shell_resolved_scc_ || el.n_ao == 1 ? el.n_val : 2.);
            hubbard.push_back(el.hubbard_u);
            if (owner->shell_resolved_scc_ && el.n_ao > 1)
            {
                reference.push_back(el.n_val - 2.);
                hubbard.push_back(el.hubbard_p);
            }
            charge_offsets.push_back(static_cast<int>(reference.size()));
        }
        shell_dq.resize(reference.size());
        owner->last_shell_populations_.reserve(fll ? 2 * static_cast<std::size_t>(frame.nlocal()) : reference.size());
    }
    if (mixer.depth() != mixing_depth())
        mixer.reset(0, owner->mix_beta(), mixing_depth());
    prepare_basis(frame);
    if (owner->boundary_ == DftbBoundary::cluster)
    {
        if (!molecular_frame || molecular_frame->nlocal() != frame.nlocal())
            molecular_frame.emplace(frame.nlocal());
        cm5.reserve(frame.nlocal());
        if (owner->has_hubbard_u())
        {
            for (auto& axis : probe_positions)
                axis.reserve(frame.nlocal());
        }
        if (mounted)
            internal::MolecularRows::prepare(molecular_pairs, frame.nlocal());
    }
    if (solvent)
    {
        reaction.reserve(frame.nlocal());
    }
    if (owner->sk_set_ != DftbSkSet::MioSketch && frame.nlocal() > 0)
    {
        prepare_filling(frame, [this](int z) -> const auto& { return sk_element(z); });
        prepare_3ob(frame);
    }
    else if (owner->electronic_temperature_ > 0 && frame.nlocal() > 0)
    {
        prepare_filling(frame, internal::dftb2::element_row);
    }
    // A failed filling or spin-table check must not cache this species order.
    spin_species.assign(numbers, numbers + frame.nlocal());
    prepare_predictor();
}

} // namespace ATV::cpu::semiempirical
