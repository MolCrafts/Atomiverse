/// @file src/cpu/semiempirical/dftb2_scf.cpp
/// @brief The DFTB2 charge loop and the populations that it iterates.
#include "dftb2_term_charge.h"
#include "dftb2_term_exchange.h"
#include "dftb2_term_external.h"
#include "dftb2_term_onsite.h"
#include "dftb2_term_point_charges.h"
#include "dftb2_term_solvent.h"
#include "dftb2_term_spin.h"
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
using internal::dftb2::ChargeTerm;
using internal::dftb2::EnergyTerms;
using internal::dftb2::ExchangeTerm;
using internal::dftb2::ExternalTerm;
using internal::dftb2::FieldTerm;
using internal::dftb2::OnsiteTerm;
using internal::dftb2::ScfOrbitals;
using internal::dftb2::ScfPopulations;
using internal::dftb2::SolventTerm;
using internal::dftb2::SpinTerm;

DFTB2::Workspace::Scf::Scf(Workspace& workspace, ScfOrbitals& orbitals, const internal::GammaLattice& gamma,
                           const StorageReal* x, const StorageReal* y, const StorageReal* z,
                           const internal::DftbImages* images, const std::vector<double>* probe)
    : w_(workspace), orbitals_(orbitals), charge_(add<ChargeTerm>(gamma, images))
{
    const auto& method = *w_.owner;
    if (w_.basis.spins > 0)
        add<SpinTerm>(w_.atomic_w, w_.shells ? &*w_.shells : nullptr);
    if (method.electric_field_ != std::array<double, 3>{})
        add<FieldTerm>(method.electric_field_, x, y, z);
    if (!method.point_charges_.empty())
    {
        add<internal::dftb2::PointChargeTerm>(method.point_charge_positions_, method.point_charges_,
                                              w_.owner->point_charge_forces_, x, y, z);
    }
    if (method.external_potential_)
    {
        if (method.external_potential_->size() != static_cast<std::size_t>(w_.basis.atoms()))
            throw std::invalid_argument("DFTB2: supply one external potential per Frame atom");
        std::span<const std::array<StorageReal, 3>> gradient;
        if (method.external_potential_gradient_)
            gradient = *method.external_potential_gradient_;
        terms_.push_back(&sampled_.emplace(w_.basis, *method.external_potential_, gradient, x, y, z));
    }
    if (w_.solvent)
        add<SolventTerm>(w_.reaction);
    if (w_.onsite)
        add<OnsiteTerm>(*w_.onsite);
    if (w_.lc)
        exchange_ = add<ExchangeTerm>(gamma, w_.hubbard, w_.lc->density, w_.S, w_.lc->exchange, x, y, z);
    if (probe)
        add<ExternalTerm<std::span<const double>>>(*probe);

    const auto n = static_cast<std::size_t>(w_.basis.orbitals());
    w_.shift_a.resize(n);
    w_.shift_b.resize(w_.basis.spins > 0 ? n : 0);
    potential_ = {w_.shift_a, w_.shift_b};
}

void DFTB2::Workspace::Scf::update_potential()
{
    std::ranges::fill(potential_.alpha, 0.);
    std::ranges::fill(potential_.beta, 0.);
    for (auto* term : terms_)
        term->add_potential(variables_->populations(), potential_);
}

void DFTB2::Workspace::Scf::start(const double* guess)
{
    const auto& sites = w_.basis;
    auto& x = w_.mix_in;
    x.resize(static_cast<std::size_t>(sites.charges()) + sites.spins);
    w_.mix_out.resize(x.size());
    if (guess)
    {
        if (guess != x.data())
            std::copy_n(guess, x.size(), x.begin());
        return;
    }
    // Spread the net charge like the valence electrons and the unpaired
    // electrons equally, on the outer shell. Affine mixing preserves both sums.
    const double excess = -w_.owner->charge_ / std::accumulate(sites.valence.begin(), sites.valence.end(), 0.);
    std::ranges::fill(x, 0.);
    for (int s = 0; s < sites.charges(); ++s)
        x[s] = excess * sites.valence[s];
    if (sites.spins > 0)
    {
        for (int a = 0; a < sites.atoms(); ++a)
        {
            x[sites.charges() + sites.spin_site[sites.first[a + 1] - 1]] =
                static_cast<double>(w_.owner->multiplicity_ - 1) / sites.atoms();
        }
    }
}

SccOutcome DFTB2::Workspace::Scf::run(const internal::dftb2::SccLimits& limits, const double* guess, Runtime* host)
{
    start(guess);
    if (w_.lc)
    {
        variables_ = std::make_unique<DensityVariables>(w_, w_.lc->density, limits.mix);
    }
    else if (w_.onsite)
    {
        variables_ = std::make_unique<BlockVariables>(w_, *w_.onsite, limits.mix);
    }
    else
    {
        variables_ = std::make_unique<SiteVariables>(w_, limits.mix);
    }
    auto& x = *variables_;
    const auto outcome = w_.solve(
        host, limits.max_iter, limits.tol, [&] { update_potential(); }, [&] { orbitals_.solve(potential_, terms_); },
        [&] { w_.set_residual(x.measure(orbitals_)); }, [&] { x.accept(); }, [&] { x.mix(orbitals_); });
    internal::dftb2::require_scc_converged(outcome.converged, outcome.residual, limits.tol, limits.max_iter);
    // The energy and the gradient belong to the accepted populations.
    update_potential();
    return outcome;
}

double DFTB2::Workspace::Scf::energy(EnergyTerms& parts)
{
    // E = Tr(P H0) + the terms. Not the band energy minus corrections:
    // the levels contain the potential times the gross populations, which
    // would leave a part that is linear in the excess populations.
    double total = orbitals_.core_energy();
    for (auto* term : terms_)
    {
        const double part = term->energy(variables_->populations());
        total += part;
        if (term == charge_)
            parts.scc = part;
        if (term == exchange_)
            parts.exchange = part;
    }
    parts.band = orbitals_.band_energy();
    return total;
}

namespace
{
ScfPopulations site_populations(std::span<const double> x, int charges)
{
    return {x.first(charges), x.subspan(charges)};
}
} // namespace

DFTB2::Workspace::SiteVariables::SiteVariables(Workspace& workspace, double mix) : w_(workspace)
{
    w_.mixer.reset(w_.mix_in.size(), mix);
}

ScfPopulations DFTB2::Workspace::SiteVariables::populations() const
{
    return site_populations(w_.mix_in, w_.basis.charges());
}

double DFTB2::Workspace::SiteVariables::measure(ScfOrbitals& orbitals)
{
    const auto& sites = w_.basis;
    const auto charges = static_cast<std::size_t>(sites.charges());
    auto& out = w_.mix_out;
    orbitals.populations(w_.ps_diag, w_.ps_diag_beta);
    std::ranges::fill(out, 0.);
    for (std::size_t i = 0; i < sites.charge_site.size(); ++i)
    {
        const double beta = sites.spins > 0 ? w_.ps_diag_beta[i] : 0.;
        out[sites.charge_site[i]] += w_.ps_diag[i] + beta;
        if (sites.spins > 0)
            out[charges + sites.spin_site[i]] += w_.ps_diag[i] - beta;
    }
    for (std::size_t s = 0; s < charges; ++s)
        out[s] -= sites.valence[s];
    double change = 0.;
    for (std::size_t i = 0; i < out.size(); ++i)
        change = std::max(change, std::abs(out[i] - w_.mix_in[i]));
    return change;
}

void DFTB2::Workspace::SiteVariables::accept() { w_.mix_in = w_.mix_out; }

void DFTB2::Workspace::SiteVariables::mix(ScfOrbitals& orbitals)
{
    const auto charges = w_.basis.charges();
    orbitals.screen(std::span{w_.mix_in}.first(charges), std::span{w_.mix_out}.first(charges));
    w_.mix_in = w_.mixer.next(w_.mix_in, w_.mix_out);
}

DFTB2::Workspace::BlockVariables::BlockVariables(Workspace& workspace, internal::dftb2::OnsiteBlocks& blocks,
                                                 double mix)
    : w_(workspace), blocks_(blocks)
{
    w_.mixer.reset(blocks_.packed_size(), mix);
    blocks_.seed(w_.mix_in);
}

ScfPopulations DFTB2::Workspace::BlockVariables::populations() const
{
    return site_populations(w_.mix_in, w_.basis.charges());
}

double DFTB2::Workspace::BlockVariables::measure(ScfOrbitals& /*orbitals*/)
{
    return blocks_.populations(w_.P, w_.S, w_.basis.first, w_.basis.spins ? &w_.Pb : nullptr);
}

void DFTB2::Workspace::BlockVariables::accept() { blocks_.update(w_.mix_in, nullptr); }

void DFTB2::Workspace::BlockVariables::mix(ScfOrbitals& /*orbitals*/) { blocks_.update(w_.mix_in, &w_.mixer); }

void DFTB2::Workspace::prepare_scf_basis(std::span<const int> first, std::span<const double> valence, bool spins)
{
    const int atoms = static_cast<int>(first.size()) - 1;
    const int n = first.back();
    basis.first.assign(first.begin(), first.end());
    basis.charge_site.resize(n);
    basis.site_atom.clear();
    basis.valence.clear();
    for (int a = 0; a < atoms; ++a)
    {
        const bool split = owner->shell_resolved_scc_ && first[a + 1] - first[a] > 1;
        for (int i = first[a]; i < first[a + 1]; ++i)
        {
            if (i == first[a] || (split && i == first[a] + 1))
                basis.site_atom.push_back(a);
            basis.charge_site[i] = static_cast<int>(basis.site_atom.size()) - 1;
        }
    }
    if (owner->shell_resolved_scc_)
    {
        basis.valence = reference;
    }
    else
    {
        basis.valence.assign(valence.begin(), valence.end());
    }
    basis.spins = !spins ? 0 : (shells ? static_cast<int>(shells->shift.size()) : atoms);
    basis.spin_site.resize(spins ? n : 0);
    for (int a = 0; spins && a < atoms; ++a)
    {
        for (int i = first[a]; i < first[a + 1]; ++i)
            basis.spin_site[i] = shells ? shells->ao_shell[i] : a;
    }
}

void DFTB2::Workspace::store_populations(bool displaced, std::vector<double>& atomic_dq,
                                         std::vector<double>& atomic_spin)
{
    const auto charges = static_cast<std::size_t>(basis.charges());
    atomic_dq.assign(basis.atoms(), 0.);
    for (std::size_t s = 0; s < charges; ++s)
        atomic_dq[basis.site_atom[s]] += mix_in[s];
    atomic_spin.assign(basis.atoms(), 0.);
    for (int a = 0; basis.spins > 0 && a < basis.atoms(); ++a)
    {
        const int begin = shells ? shells->offset[a] : a;
        const int end = shells ? shells->offset[a + 1] : a + 1;
        for (int s = begin; s < end; ++s)
            atomic_spin[a] += mix_in[charges + s];
    }
    // A displaced probe must not replace the results of the caller's geometry.
    if (displaced)
        return;
    if (shells)
        std::copy(mix_in.begin() + static_cast<std::ptrdiff_t>(charges), mix_in.end(), shell_in.begin());
    if (owner->shell_resolved_scc_)
    {
        auto& populations = owner->last_shell_populations_;
        populations.resize(charges);
        for (std::size_t s = 0; s < charges; ++s)
        {
            shell_dq[s] = mix_in[s];
            populations[s] = mix_in[s] + reference[s];
        }
    }
    if (onsite && !owner->hubbard_correction_.empty())
    {
        owner->e_u_ = onsite->energy();
        if (!owner->shell_resolved_scc_)
            onsite->shell_populations(owner->last_shell_populations_);
    }
}

} // namespace ATV::cpu::semiempirical
