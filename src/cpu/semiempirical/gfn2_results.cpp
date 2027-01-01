/// @file src/cpu/semiempirical/gfn2_results.cpp
/// @brief GFN2-xTB publication of converged results to the method and Frame.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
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

void GFN2::require_molecular_moments_() const
{
    if (boundary_ != DftbBoundary::cluster)
        throw std::logic_error("GFN2: molecular moments require cluster boundary");
    if (last_charges().empty())
        throw std::logic_error("GFN2: call calc_energy or calc_forces before reading molecular moments");
}

std::array<double, 3> GFN2::last_dipole() const
{
    require_molecular_moments_();
    return molecular_dipole_;
}

std::array<double, 6> GFN2::last_quadrupole() const
{
    require_molecular_moments_();
    return molecular_quadrupole_;
}

double GFN2::last_homo_lumo_gap() const
{
    const auto alpha = static_cast<std::size_t>(n_occ_);
    if (alpha == 0 || alpha >= orbital_energies_.size())
        return std::numeric_limits<double>::quiet_NaN();
    return orbital_energies_[alpha] - orbital_energies_[alpha - 1];
}

double GFN2::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN2::clear_results_()
{
    Semiempirical::clear_results_();
    gas_ev_ = screened_ev_ = std::numeric_limits<double>::quiet_NaN();
    mutable_scc_iterations_() = 0;
    orbital_energies_.clear();
    occupations_.clear();
    alpha_occupations_.clear();
    beta_occupations_.clear();
    entropy_ = 0.;
    scc_residual_ = 0.;
}

void GFN2::launch(const LaunchContext& ctx)
{
    clear_results_();
    std::optional<cpu::internal::OpenPositions> open;
    if (!provides_system_stress())
        open.emplace(ctx.frame);

    if (uses_cpcmx_() && (ctx.forces_requested || ctx.stress_requested))
        throw std::invalid_argument("GFN2: CPCM-X gradients and stress are unavailable, use calc_energy");
    auto& f = ctx.frame;
    if (f.nlocal() < 1)
        throw std::invalid_argument("GFN2: empty frame");

    if (!evaluation_)
        throw std::logic_error("GFN2: build before launch");
    const auto out = evaluation_->run(ctx);
    // The final diagonalization gives every level even when only occupied
    // vectors were back-transformed. Undo the parameter conversion for spectra.
    const auto& levels = evaluation_->alpha_channel.energies;
    orbital_energies_.resize(levels.size());
    std::ranges::transform(levels, orbital_energies_.begin(), [](double eh) { return eh / kXtbEvInHartree; });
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
