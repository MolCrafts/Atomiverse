/// @file src/cpu/semiempirical/gfn1_results.cpp
/// @brief GFN1 evaluation and publication of accepted results.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "gfn1_workspace.h"

#include <limits>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
std::array<double, 3> GFN1::last_dipole() const
{
    if (boundary_ != DftbBoundary::cluster)
        throw std::logic_error("GFN1: molecular dipole requires cluster boundary");
    if (last_charges().empty())
        throw std::logic_error("GFN1: call calc_energy or calc_forces before reading the molecular dipole");
    return dipole_;
}

double GFN1::last_homo_lumo_gap() const
{
    if (n_alpha_ == 0 || n_alpha_ >= orbital_energies_.size())
        return std::numeric_limits<double>::quiet_NaN();
    return orbital_energies_[n_alpha_] - orbital_energies_[n_alpha_ - 1];
}

void GFN1::clear_results_()
{
    Semiempirical::clear_results_();
    mutable_scc_iterations_() = 0;
    orbital_energies_.clear();
    occupations_.clear();
    bond_orders_.clear();
    n_alpha_ = 0;
    electron_count_ = 0;
    entropy_ = 0;
    scc_residual_ = 0;
}

void GFN1::launch(const LaunchContext& ctx)
{
    clear_results_();
    std::optional<cpu::internal::OpenPositions> open;
    if (boundary_ == DftbBoundary::cluster)
        open.emplace(ctx.frame);
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN1: empty frame");
    if (!work_)
        throw std::logic_error("GFN1: build before launch");
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = ctx.forces_requested;
    const bool do_stress = ctx.stress_requested && provides_system_stress();
    internal_energy_ = work_->evaluate(ctx, *this, do_f || do_stress);
    auto& thermal = work_->thermal;
    const auto& out = thermal.out;
    solvation_ev_ = thermal.solvation * units::kHartreeInEv;
    // Only a full diagonalization can pass SccResidual. The eigenvalues
    // include the virtual levels even when only occupied vectors were transformed.
    occupations_ = thermal.filling->occupations();
    n_alpha_ = thermal.sys.n_occ + thermal.sys.unpaired;
    orbital_energies_.resize(thermal.energies.size());
    constexpr double ev_per_hartree = 1. / basis_data::kXtbEvInHartree;
    for (std::size_t i = 0; i < orbital_energies_.size(); ++i)
        orbital_energies_[i] = thermal.energies[i] * ev_per_hartree;
    auto& charges = mutable_charges_();
    charges.resize(n_at);
    bond_orders_.resize(charges.size() * charges.size());
    thermal.bond_orders(bond_orders_);
    for (int i = 0; i < n_at; ++i)
        charges[i] = -thermal.q_at[i];
    if (!work_->lattice)
    {
        // Accumulate about the first atom so charge roundoff does not grow
        // with the distance to the input origin. Translate back with exact Q.
        const auto& sys = thermal.sys;
        const auto& origin = sys.xyz.front();
        for (int k = 0; k < 3; ++k)
        {
            dipole_[k] = charge_ * origin[k];
            for (int a = 1; a < n_at; ++a)
                dipole_[k] += charges[a] * (sys.xyz[a][k] - origin[k]);
        }
        // Electronic contribution -Tr(P D). Symmetry doubles the strict
        // lower triangle and each diagonal midpoint integral vanishes.
        std::size_t index = 0;
        for (int mu = 1; mu < sys.n_ao; ++mu)
        {
            for (int nu = 0; nu < mu; ++nu)
            {
                const auto& moment = sys.centered_dipoles[index++];
                for (int k = 0; k < 3; ++k)
                    dipole_[k] -= 2 * out.P(nu, mu) * moment[k];
            }
        }
    }
    auto charge_column = f.span(kAtom_charge);
    for (int i = 0; i < n_at; ++i)
        charge_column[i] = charges[i] * work_->charge;
    electron_count_ = out.electron_count;
    entropy_ = out.entropy;

    set_energy_ev_(internal_energy_ - thermal.filling->ts_eh() * units::kHartreeInEv);
    accept_results_(f);
    scc_residual_ = out.residual;
    mutable_scc_iterations_() = out.iterations;
    f.meta.get(kEnergy) += energy_ev_() * work_->energy;
    f.meta.get(kEnergyElectronic) += energy_ev_() * work_->energy;

    if (do_stress && work_->lattice)
    {
        auto& virial = f.meta.get(kStress);
        const auto& strain = work_->lattice->strain();
        for (std::size_t k = 0; k < strain.size(); ++k)
            virial[k] -= strain[k] * units::kHartreeInEv * work_->energy;
    }
    if (do_f)
    {
        const double fac = units::kHartreePerBohrInEvPerAngstrom * work_->force;
        const auto& grad_ha_bohr = work_->grad_ha_bohr;
        for (int a = 0; a < n_at; ++a)
        {
            fx[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace ATV::cpu::semiempirical
