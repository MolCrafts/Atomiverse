/// @file src/cpu/semiempirical/dftb2_workspace_spin.h
/// @brief Prepare species-dependent charge, spin and predictor storage.
#pragma once

#include "dftb2_workspace_filling.h"
#include "dftb2_workspace_gamma.h"
#include "dftb2_workspace_state.h"
#include "gfn1_mixing.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

inline constexpr const char* kDftbSpinHowto = "; call set_spin(basis_data::kDftbSpinConstantsPbeHa)";

} // namespace ATV::cpu::semiempirical::internal::dftb2

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_spin(const Frame& frame)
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
    if (owner->shell_resolved_scc_ || has_d_shell || fll || owner->range_separation_)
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
        cm5.reserve(frame.nlocal());
    if (solvent)
    {
        reaction.reserve(frame.nlocal());
    }
    if (owner->sk_set_ != DftbSkSet::MioSketch && frame.nlocal() > 0)
    {
        prepare_filling(frame, [this](int z) -> const auto& { return sk_element(z); });
        prepare_3ob(frame);
    }
    // A failed filling or spin-table check must not cache this species order.
    spin_species.assign(numbers, numbers + frame.nlocal());
    prepare_predictor();
}

inline int DFTB2::Workspace::mixing_depth() const
{
    // Shell populations add residuals. Their square root keeps the Gram work
    // within the quadratic charge shift.
    const int depth = owner->shell_resolved_scc_ ? internal::gfn1_history_depth(charge_offsets.back())
                                                 : internal::dftb2::kSccMixDepth;
    // Independent thermal spin populations introduce additional slowly
    // relaxing modes. Retain more charge/spin residuals for their coupled
    // Anderson solve. The mixer drops linearly dependent history itself.
    return owner->multiplicity_ > 1 && owner->electronic_temperature_ > 0 ? std::max(depth, 24) : depth;
}

inline void DFTB2::Workspace::prepare_predictor()
{
    if (weights.empty())
        return;
    const auto n = spin_species.size();
    predictor_species.reserve(n);
    const auto size = charge_count() + (shells ? shell_in.size() : n);
    prediction.resize(size);
    accepted.resize(size);
    // A failed solve on a smaller system must not truncate valid history.
    if (history.size() < size * weights.size())
        history.resize(size * weights.size());
}

inline void DFTB2::Workspace::prepare_basis(const Frame& frame)
{
    const int n = frame.nlocal();
    if (owner->has_hubbard_u() && owner->boundary_ == DftbBoundary::lattice)
        dV.resize(n);
    const auto* species = frame.span(kAtom_atomic_number).data();
    if (owner->multiplicity_ == 1 || !owner->shell_resolved_spin_)
        shells.reset();
    if (owner->multiplicity_ == 1)
    {
        if (owner->electronic_temperature_ > 0 && n > 0 && owner->sk_set_ == DftbSkSet::MioSketch)
        {
            prepare_filling(frame, internal::dftb2::element_row);
        }
        owner->occupations_.reserve((has_d_shell ? 9 : 4) * static_cast<std::size_t>(n));
        if (owner->range_separation_ && n > 0)
            prepare_lc(frame);
        if (owner->onsite_ || !owner->hubbard_correction_.empty())
        {
            if (!onsite)
                onsite.emplace();
            std::span<const DftbOnsiteIntegral> rows;
            if (owner->onsite_)
                rows = *owner->onsite_;
            onsite->prepare({species, static_cast<std::size_t>(n)}, rows, owner->hubbard_correction_,
                            owner->shell_resolved_scc_);
            mixer.reset(onsite->packed_size(), owner->mix_beta());
        }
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
