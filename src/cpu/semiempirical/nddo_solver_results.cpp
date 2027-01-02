/// @file src/cpu/semiempirical/nddo_solver_results.cpp
/// @brief SCF energy, converged observables and result invalidation.

#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_dipole.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_spin.h"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "nddo_solver_methods.h"
#include "nddo_solver_results.h"

namespace ATV::cpu::semiempirical
{

void internal::reserve_nddo_results(ATV::semiempirical::NDDOResult& result, std::size_t atoms, std::size_t orbitals,
                                    bool unrestricted)
{
    result.mulliken_charges.reserve(atoms);
    const auto packed = orbitals * (orbitals + 1) / 2;
    result.packed_density.reserve(packed);
    if (unrestricted)
    {
        result.packed_alpha_density.reserve(packed);
        result.packed_beta_density.reserve(packed);
        result.spin_populations.reserve(atoms);
        result.alpha_orbital_energies_ev.reserve(orbitals);
        result.alpha_occupations.reserve(orbitals);
        result.beta_orbital_energies_ev.reserve(orbitals);
        result.beta_occupations.reserve(orbitals);
    }
    else
    {
        result.orbital_energies_ev.reserve(orbitals);
        result.occupations.reserve(orbitals);
    }
    result.forces_ev_a.reserve(3 * atoms);
}

void NDDOSolver::scf_check()
{
    ++scf_iter_;
    double electronic_ev =
        electronic_energy_ev(system_.n_orbitals, unrestricted_ ? scf_spin_ : scf_density_, scf_hcore_, scf_fock_);
    if (unrestricted_)
        electronic_ev += electronic_energy_ev(system_.n_orbitals, beta_density_, scf_hcore_, beta_fock_);
    const double total_ev = electronic_ev + scf_nuc_ev_;
    if (!std::isfinite(total_ev))
        throw std::runtime_error("NDDO non-finite SCF energy");
    const double energy_delta = std::abs(total_ev - scf_prev_energy_ev_);

    result_.iterations = scf_iter_;
    result_.total_energy_ev = total_ev;
    result_.energy_ha = total_ev * units::kEvInHartree;
    result_.mulliken_charges.resize(system_.atoms.size());
    atomic_charges_from_packed_density(system_, scf_density_, result_.mulliken_charges);
    scf_energy_delta_ = energy_delta;
    if (scf_delta_ <= density_tol() && energy_delta <= energy_tol())
    {
        // Heat of formation: (E_elec + E_nuc − Σ eisol)·(eV→kcal) + Σ atomic
        // ΔHf.
        double sum_eisol = 0.0;
        double sum_atheat = 0.0;
        for (const auto& atom : system_.atoms)
        {
            const auto* p = atom.params;
            if (p == nullptr)
            {
                throw std::runtime_error("NDDO parameters missing during heat-of-formation");
            }
            sum_eisol += p->eisol;
            sum_atheat += ATV::semiempirical::nddo_atomic_heat_kcal_mol(method(), atom.atomic_number);
        }
        result_.dipole_debye =
            internal::nddo_dipole(system_, scf_density_, result_.mulliken_charges, scf_x_, scf_y_, scf_z_);
        // The rounded thermochemical convention applies to the atomic
        // reference only. Keep physical units at the result boundary.
        if (internal::nddo_solver_rules(method(), charge()).rounded_atomic_heat)
            sum_atheat *= ATV::semiempirical::kAm1EvToKcalMol / 23.061;
        result_.heat_of_formation_kcal_mol = (total_ev - sum_eisol) * ATV::semiempirical::kAm1EvToKcalMol + sum_atheat;
        return;
    }
    scf_prev_energy_ev_ = total_ev;
}

void NDDOSolver::compute_orbitals()
{
    if (!built_ || !result_.converged)
        throw std::runtime_error("NDDO orbital energies require a converged density");
    // DIIS trial matrices belong to the next iteration. The SCF energy and
    // these levels use the same unshifted F(P) of the accepted density.
    result_.packed_density = scf_density_;
    if (unrestricted_)
    {
        result_.packed_alpha_density = scf_spin_;
        result_.packed_beta_density = beta_density_;
        result_.alpha_homo_lumo_gap_ev = diagonalizer_.spectrum_packed(
            scf_fock_, system_.n_alpha, 1, result_.alpha_orbital_energies_ev, result_.alpha_occupations);
        result_.beta_homo_lumo_gap_ev = diagonalizer_.spectrum_packed(
            beta_fock_, system_.n_beta, 1, result_.beta_orbital_energies_ev, result_.beta_occupations);
        internal::nddo_spin(system_, scf_spin_, beta_density_, result_);
    }
    else
    {
        result_.homo_lumo_gap_ev = diagonalizer_.spectrum_packed(scf_fock_, system_.n_beta, 2,
                                                                 result_.orbital_energies_ev, result_.occupations);
    }
}

void NDDOSolver::invalidate_result() noexcept
{
    result_.converged = false;
    result_.dipole_debye.reset();
    result_.n_alpha.reset();
    result_.n_beta.reset();
    result_.spin_populations.clear();
    result_.spin_squared.reset();
    result_.iterations = 0;
    result_.energy_ha = std::numeric_limits<double>::quiet_NaN();
    result_.total_energy_ev = std::numeric_limits<double>::quiet_NaN();
    result_.heat_of_formation_kcal_mol = std::numeric_limits<double>::quiet_NaN();
    result_.mulliken_charges.clear();
    result_.forces_ev_a.clear();
    result_.packed_density.clear();
    result_.packed_alpha_density.clear();
    result_.packed_beta_density.clear();
    result_.orbital_energies_ev.clear();
    result_.occupations.clear();
    result_.alpha_orbital_energies_ev.clear();
    result_.alpha_occupations.clear();
    result_.beta_orbital_energies_ev.clear();
    result_.beta_occupations.clear();
    result_.homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
    result_.alpha_homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
    result_.beta_homo_lumo_gap_ev = std::numeric_limits<double>::quiet_NaN();
}

} // namespace ATV::cpu::semiempirical
