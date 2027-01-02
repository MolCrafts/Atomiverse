/// @file src/cpu/semiempirical/gfn2_results.cpp
/// @brief GFN2-xTB publication of converged results to the method and Frame.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/frame/pbc.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
using basis_data::kXtbEvInHartree;

void GFN2::require_molecular_result_() const
{
    if (boundary_ != DftbBoundary::cluster)
        throw std::logic_error("GFN2: molecular results require cluster boundary");
    if (last_charges().empty())
        throw std::logic_error("GFN2: call calc_energy or calc_forces before reading molecular results");
}

std::array<double, 3> GFN2::last_dipole() const
{
    require_molecular_result_();
    return molecular_dipole_;
}

std::array<double, 6> GFN2::last_quadrupole() const
{
    require_molecular_result_();
    return molecular_quadrupole_;
}

namespace
{
double frontier_gap(std::span<const double> levels, int occupied)
{
    const auto count = static_cast<std::size_t>(occupied);
    if (count == 0 || count >= levels.size())
        return std::numeric_limits<double>::quiet_NaN();
    return levels[count] - levels[count - 1];
}
} // namespace

double GFN2::last_homo_lumo_gap() const { return last_alpha_homo_lumo_gap(); }

double GFN2::last_alpha_homo_lumo_gap() const { return frontier_gap(last_alpha_orbital_energies(), n_occ_); }

double GFN2::last_beta_homo_lumo_gap() const { return frontier_gap(last_beta_orbital_energies(), n_paired_); }

double GFN2::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN2::clear_results_() noexcept
{
    Semiempirical::clear_results_();
    gas_ev_ = screened_ev_ = std::numeric_limits<double>::quiet_NaN();
    mutable_scc_iterations_() = 0;
    orbital_energies_.clear();
    beta_orbital_energies_.clear();
    occupations_.clear();
    alpha_occupations_.clear();
    beta_occupations_.clear();
    entropy_ = 0.;
    scc_residual_ = 0.;
}

void GFN2::prepare(const BuildContext& qm_ctx)
{
    clear_results_();
    Context local;
    prepare_basis_({local, qm_ctx.frame});
    if (evaluation_->lattice)
    {
        evaluation_->qm.emplace(qm_ctx.frame, neighbor_cutoff());
    }
    else
    {
        // Size all n(n-1) entries before launch. A fixed, nonperiodic
        // cell avoids rebuilding the bin grid as the molecule changes.
        Frame positions(evaluation_->n_at);
        positions.box = Box(Mat3::diagonal(2., 2., 2.), {false, false, false});
        evaluation_->qm.emplace(positions, 1.);
    }
}

void GFN2::evaluate(const LaunchContext& qm_ctx)
{
    clear_results_();
    if (!evaluation_ || !evaluation_->qm || qm_ctx.frame.nlocal() != evaluation_->n_at)
        throw std::invalid_argument("GFN2: prepare the QM geometry before evaluation");
    auto& qm = *evaluation_->qm;
    const auto rows = qm.pairs.context();
    if (evaluation_->lattice)
    {
        rows.frame.box = qm_ctx.frame.box;
        const int n = evaluation_->n_at;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::copy_n(qm_ctx.frame.span(key).data(), n, rows.frame.span(key).data());
        std::fill_n(rows.frame.span(kAtom_image).data(), 3 * n, ImageInt{0});
        md::wrap_owned(rows.frame, n);
        rows.runtime.md.comm->borders(rows);
        qm.neighbor.launch(rows);
    }
    evaluate_with_rows_(qm_ctx, rows);
}

void GFN2::launch(const LaunchContext& ctx)
{
    clear_results_();
    if (!evaluation_ || evaluation_->qm)
        throw std::logic_error("GFN2: build before launch");
    evaluate_with_rows_(ctx, ctx);
}

void GFN2::evaluate_with_rows_(const LaunchContext& ctx, const LaunchContext& rows)
{
    if (uses_cpcmx_() && (ctx.forces_requested || ctx.stress_requested))
        throw std::invalid_argument("GFN2: CPCM-X gradients and stress are unavailable, use calc_energy");
    auto& f = ctx.frame;
    if (f.nlocal() < 1)
        throw std::invalid_argument("GFN2: empty frame");

    const auto out = evaluation_->run(ctx, rows);
    // The final diagonalization gives every level even when only occupied
    // vectors were back-transformed. Undo the parameter conversion for spectra.
    const auto publish = [shift = evaluation_->field_shift](const Evaluation::Channel& channel,
                                                            std::vector<double>& levels) {
        levels.resize(channel.energies.size());
        std::ranges::transform(channel.energies, levels.begin(),
                               [shift](double eh) { return (eh + shift) / kXtbEvInHartree; });
    };
    publish(evaluation_->alpha_channel, orbital_energies_);
    if (evaluation_->polarized())
        publish(evaluation_->beta_channel, beta_orbital_energies_);
    occupations_ = evaluation_->occupations;
    alpha_occupations_ = evaluation_->spin_occupations[0];
    beta_occupations_ = evaluation_->spin_occupations[1];
    entropy_ = evaluation_->entropy;
    internal_energy_ = out.energy_eh * units::kHartreeInEv;
    set_energy_ev_((out.energy_eh - evaluation_->width_eh * entropy_) * units::kHartreeInEv);
    scc_residual_ = out.residual;
    mutable_scc_iterations_() = out.iterations;
    if (!evaluation_->lattice)
        evaluation_->molecular_moments();
    mutable_charges_() = output_.q;
    accept_results_(f);
    f.meta.get(kEnergy) += last_energy();
    f.meta.get(kEnergyElectronic) += last_energy();
    StorageReal* qcol = f.span(kAtom_charge);
    const int n = f.nlocal();
    for (int a = 0; a < n; ++a)
        qcol[a] = static_cast<StorageReal>(last_charges()[static_cast<std::size_t>(a)] * evaluation_->charge_scale);
    if (ctx.stress_requested && provides_system_stress())
    {
        auto& virial = f.meta.get(kStress);
        for (int k = 0; k < 6; ++k)
            virial[k] -= in_frame_units_(out.strain[k] * units::kHartreeInEv);
    }
    if (ctx.forces_requested)
    {
        AccReal* fx = f.span(kAtom_fx);
        AccReal* fy = f.span(kAtom_fy);
        AccReal* fz = f.span(kAtom_fz);
        const double fac = units::kHartreePerBohrInEvPerAngstrom * evaluation_->force_scale;
        for (int a = 0; a < n; ++a)
        {
            fx[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-out.grad[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}
} // namespace ATV::cpu::semiempirical
