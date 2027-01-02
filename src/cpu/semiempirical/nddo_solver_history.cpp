/// @file src/cpu/semiempirical/nddo_solver_history.cpp
/// @brief Prepare the warm start and stage or accept both spin densities.

#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"

#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::semiempirical
{

void NDDOSolver::scf_prepare(const cpu::Frame& frame)
{
    invalidate_result();
    if (!built_)
    {
        throw std::runtime_error("NDDOSolver::scf_prepare called before build()");
    }
    validate_supported_atoms_(frame);
    const auto species = frame.span(kAtom_atomic_number);
    bool same_system = frame.nlocal() == n_atoms_;
    for (int i = 0; same_system && i < n_atoms_; ++i)
        same_system = species[i] == system_.atoms[i].atomic_number;
    if (!same_system)
    {
        build(frame);
    }
    else
    {
        require_contacts_(frame);
    }

    scf_x_ = frame.span(kAtom_x);
    scf_y_ = frame.span(kAtom_y);
    scf_z_ = frame.span(kAtom_z);

    const auto hcore = NDDOHCoreBuilder{}.build(system_, scf_x_, scf_y_, scf_z_);
    scf_hcore_ = hcore.packed_hcore;
    scf_nuc_ev_ = hcore.nuclear_repulsion_ev;
    // Warm-start from the last converged density when available (AIMD / opt).
    // Do not clear has_density_ before this branch — that would force a cold
    // start every step and break multi-step MD/Minimize SCF stability.
    scf_density_ = has_density_ ? density_ : state_.initial_packed_density;
    scf_spin_ = has_density_ ? spin_density_ : state_.initial_spin_density;
    if (unrestricted_)
    {
        for (std::size_t k = 0; k < scf_density_.size(); ++k)
            beta_density_[k] = scf_density_[k] - scf_spin_[k];
    }
    // Two-center blocks depend only on geometry: compute them once per solve
    // (unless they exceed the builder's memory budget) and reuse them in
    // every Fock build of this SCF.
    fock_builder_.cache_two_center(system_, scf_x_, scf_y_, scf_z_);
    build_scf_focks_();
    scf_prev_energy_ev_ = std::numeric_limits<double>::infinity();
    scf_delta_ = std::numeric_limits<double>::infinity();
    scf_energy_delta_ = std::numeric_limits<double>::infinity();
    scf_iter_ = 0;
    scf_coeff_.clear();
    // The guess Fock is diagonalized as is; DIIS history starts afresh.
    diis_count_ = 0;
    diis_next_ = 0;
    scf_fock_diis_ = scf_fock_;
    if (unrestricted_)
        beta_trial_ = beta_fock_;
    scf_commutator_ = std::numeric_limits<double>::infinity();
}

void NDDOSolver::stage_density()
{
    const auto packed_size = static_cast<std::size_t>(system_.n_orbitals) * (system_.n_orbitals + 1) / 2;
    pending_density_valid_ = false;
    if (!built_ || !result_.converged || scf_density_.size() != packed_size || scf_spin_.size() != packed_size)
        throw std::runtime_error("NDDO cannot accept an unconverged density");
    pending_density_ = scf_density_;
    pending_spin_density_ = scf_spin_;
    pending_density_valid_ = true;
}

void NDDOSolver::commit_staged_density() noexcept
{
    if (!pending_density_valid_)
        return;
    density_.swap(pending_density_);
    spin_density_.swap(pending_spin_density_);
    has_density_ = true;
    pending_density_valid_ = false;
}

void NDDOSolver::commit_density()
{
    stage_density();
    commit_staged_density();
}

void NDDOSolver::reset_history() noexcept
{
    invalidate_result();
    density_.clear();
    spin_density_.clear();
    has_density_ = false;
    pending_density_valid_ = false;
}

} // namespace ATV::cpu::semiempirical
