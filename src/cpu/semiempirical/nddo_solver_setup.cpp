/// @file src/cpu/semiempirical/nddo_solver_setup.cpp
/// @brief Validate the molecular inputs and size the NDDO workspace.

#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/semiempirical/nddo_geometry.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "nddo_solver_methods.h"
#include "nddo_solver_results.h"

namespace ATV::cpu::semiempirical
{

namespace
{

std::vector<double> packed_density_from_diagonal(const std::vector<double>& diagonal)
{
    std::vector<double> packed(diagonal.size() * (diagonal.size() + 1u) / 2u, 0.0);
    for (std::size_t i = 0; i < diagonal.size(); ++i)
    {
        packed[packed_index(static_cast<int>(i), static_cast<int>(i))] = diagonal[i];
    }
    return packed;
}

std::vector<double> scaled_density(const std::vector<double>& density, double scale)
{
    auto out = density;
    for (auto& value : out)
    {
        value *= scale;
    }
    return out;
}

} // namespace

NDDOSolver::NDDOSolver(ATV::semiempirical::SemiEmpiricalMethod method, int charge, int multiplicity, bool sto6g)
    : NddoControls(method, charge, multiplicity), sto6g_(sto6g || internal::nddo_solver_rules(method, charge).sto6g)
{
    result_.method = method;
    result_.reference = std::string("Internal ") + ATV::semiempirical::nddo_method_name(method) +
                        (sto6g_ ? "/STO-6G" : "/NDDO reference data");
}

void NDDOSolver::set_controls(const NddoControls& method)
{
    set_max_iter(method.max_iter());
    set_convergence(method.density_tol(), method.energy_tol());
}

void NDDOSolver::build(const cpu::Frame& reference, const LaunchContext* mounted)
{
    built_ = false;
    reset_history();
    validate_supported_atoms_(reference);
    fock_builder_.release_two_center();
    system_ = NDDOSystem{reference, charge(), multiplicity(), method(), sto6g_, mounted};
    require_contacts_(reference);
    unrestricted_ = system_.n_alpha != system_.n_beta;
    if (unrestricted_ && internal::nddo_solver_rules(method(), charge()).shell != internal::NddoShell::unrestricted)
        throw std::runtime_error("Only AM1 supports unrestricted NDDO");
    state_.initial_diagonal_density = initial_diagonal_density_guess(system_);
    state_.initial_packed_density = packed_density_from_diagonal(state_.initial_diagonal_density);
    state_.initial_spin_density =
        scaled_density(state_.initial_packed_density,
                       unrestricted_ ? static_cast<double>(system_.n_alpha) / system_.n_electrons : 0.5);
    const auto hcore = NDDOHCoreBuilder{}.build(system_, reference);
    state_.packed_hcore = hcore.packed_hcore;
    state_.nuclear_repulsion_ev = hcore.nuclear_repulsion_ev;
    one_center_.clear();
    one_center_.reserve(system_.atoms.size());
    for (const auto& atom : system_.atoms)
        one_center_.push_back(NDDOOneCenterIntegralBuilder{}.build(atom));
    fock_builder_.build_into_(system_, reference.span(kAtom_x), reference.span(kAtom_y), reference.span(kAtom_z),
                              state_.packed_hcore, state_.initial_packed_density, state_.initial_spin_density,
                              state_.initial_one_center_fock, one_center_);

    diagonalizer_.build(system_.n_orbitals);
    const auto n = static_cast<std::size_t>(system_.n_orbitals);
    scf_coeff_.reserve(n * n);
    density_builder_.dense_.resize(n * n);
    n_atoms_ = reference.nlocal();
    scf_delta_ = std::numeric_limits<double>::infinity();
    scf_energy_delta_ = std::numeric_limits<double>::infinity();
    internal::reserve_nddo_results(result_, static_cast<std::size_t>(n_atoms_), n, unrestricted_);
    force_scratch_.resize(3 * static_cast<std::size_t>(n_atoms_));
    scf_fock_.resize(state_.initial_packed_density.size());
    density_.reserve(state_.initial_packed_density.size());
    spin_density_.reserve(state_.initial_spin_density.size());
    pending_density_.reserve(state_.initial_packed_density.size());
    pending_spin_density_.reserve(state_.initial_spin_density.size());
    if (unrestricted_)
    {
        const auto packed = state_.initial_packed_density.size();
        beta_coeff_.reserve(n * n);
        beta_density_.resize(packed);
        beta_trial_.resize(packed);
        beta_fock_.resize(packed);
        scf_fock_diis_.resize(packed);
        diis_f_.reserve(n * n);
        diis_p_.reserve(n * n);
        diis_fp_.reserve(n * n);
        for (int k = 0; k < kDiisVectors; ++k)
        {
            diis_error_[k].reserve(n * (n - 1));
            diis_fock_[k].reserve(packed);
            beta_history_[k].reserve(packed);
        }
    }
    built_ = true;
}

void NDDOSolver::validate_supported_atoms_(const cpu::Frame& frame) const
{
    const auto rules = internal::nddo_solver_rules(method(), charge(), multiplicity());
    if (rules.shell == internal::NddoShell::unsupported)
        throw std::runtime_error("NDDOSolver: unsupported semiempirical method");
    if (rules.state_error)
        throw std::invalid_argument(rules.state_error);
    if (frame.nlocal() < 1)
        throw std::invalid_argument("NDDO requires at least one atom");
    const std::array coordinates{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        for (const auto& axis : coordinates)
        {
            if (!std::isfinite(axis[i]))
                throw std::invalid_argument("NDDO non-finite coordinate");
        }
    }
    const int* __restrict sp_type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int z = sp_type[i];
        if (!ATV::semiempirical::nddo_has_parameter(method(), z))
        {
            throw std::runtime_error("NDDO parameters unavailable for atomic number " + std::to_string(z));
        }
    }
}

void NDDOSolver::require_contacts_(const cpu::Frame& frame) const
{
    // Refuse overlapping nuclei before any integral or Fock work.
    ATV::semiempirical::require_nddo_contacts(system_.method, system_.atoms.size(), frame.span(kAtom_atomic_number),
                                              frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z),
                                              system_.neighbors.pairs());
}

} // namespace ATV::cpu::semiempirical
