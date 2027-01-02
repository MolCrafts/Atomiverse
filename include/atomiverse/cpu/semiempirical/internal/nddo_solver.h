/// @file cpu/semiempirical/internal/nddo_solver.h
/// @brief Internal NDDO engine (not a public bag API).
#pragma once

#include <array>
#include <string>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/cpu/semiempirical/nddo_density.h"
#include "atomiverse/cpu/semiempirical/nddo_fock.h"
#include "atomiverse/cpu/semiempirical/nddo_hcore.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"
#include "atomiverse/semiempirical/nddo_controls.h"

namespace ATV::cpu::semiempirical
{

struct NDDOScfState
{
    std::vector<double> initial_diagonal_density;
    std::vector<double> initial_packed_density;
    std::vector<double> initial_spin_density;
    std::vector<double> packed_hcore;
    std::vector<double> initial_one_center_fock;
    double nuclear_repulsion_ev = 0.0;
};

/// @brief Inner solver for MNDO-form NDDO methods.
///
/// `build()` validates and sizes method data for the current atom set.
/// AM1 uses unrestricted orbitals for unequal spin occupations.
///
/// Nuclear forces use three-direction forward analytic differentiation of the
/// same scalar pair integrals used by the energy, contracted with converged
/// density. The NDDO basis is orthonormal, so there is no overlap Pulay term.
/// Stationarity removes the density response term. Pair work is quadratic in
/// atom count and temporary derivative matrices contain only two atoms.
///
/// Self-consistency is `NddoMethod` (`cpu::Driver<nddo::Phase>`). This
/// class is the step body: `scf_prepare`, then one call each of
/// `scf_diagonalize`, `scf_density`, `scf_fock`, and `scf_check` per
/// iteration. Each Fock build is Pulay-DIIS extrapolated (six vectors, residual
/// F P - P F) for the next diagonalization; energy and the density/energy
/// convergence residuals always use the unextrapolated F(P).
/// Forces feed Evaluate / MD / Minimize through `AM1` / `RM1`.
class NDDOSolver : public ATV::semiempirical::NddoControls
{
  public:
    /// @param method Parameter set.
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    /// @param sto6g STO-6G overlaps and rounded electrostatic constants.
    explicit NDDOSolver(ATV::semiempirical::SemiEmpiricalMethod method = ATV::semiempirical::SemiEmpiricalMethod::AM1,
                        int charge = 0, int multiplicity = 1, bool sto6g = false);

    void build(const cpu::Frame& reference, const LaunchContext* mounted = nullptr);

    /// @brief Take the tolerances and the iteration cap of the owning method.
    ///        The workspace stays.
    /// @param method Owner of this solver.
    void set_controls(const ATV::semiempirical::NddoControls& method);

    /// @brief Guess Fock and warm-start density for one SCF.
    /// @param frame Geometry [Å]. Not modified.
    /// @param mounted Parent list and image owners, or null for a private molecule.
    /// Rebuilds when atom count or elements change; discards the old guess.
    /// @throws std::runtime_error if `build()` has not run, the method cannot
    ///         handle the spin state or the parent list misses a molecular pair.
    /// @throws std::invalid_argument for empty or non-finite geometry, or for
    ///         atom pairs closer than `kNddoContactFraction` x their
    ///         covalent-radius sum (`require_nddo_contacts`).
    void scf_prepare(const cpu::Frame& frame, const LaunchContext* mounted = nullptr);
    /// @brief Diagonalize the current packed Fock matrix.
    void scf_diagonalize();
    /// @brief Build the new density and its residual.
    void scf_density();
    /// @brief Rebuild the Fock matrix from the new density.
    void scf_fock();
    /// @brief Energy, charges, and the density / energy residuals.
    ///
    /// When both residuals are inside their tolerances, fills the heat of
    /// formation. Accepted warm-start density changes only in commit_density().
    /// Does not set `result().converged`: `NddoMethod` polls a Criterion on the
    /// published residuals. Throws for non-finite energy or missing parameters.
    void scf_check();

    /// @brief Diagonalize the accepted F(P) after any force relaxation.
    void compute_orbitals();
    /// @brief Withdraw the current result without losing the accepted density.
    void invalidate_result() noexcept;

    /// @brief Accept current converged density as the next normal solve's guess.
    /// Called only after the complete method operation succeeds; initial-force
    /// preparation and rejected or exploratory trials must not call this.
    void commit_density();
    /// Prepare a complete candidate before the parent physical-step commit.
    void stage_density();
    void commit_staged_density() noexcept;
    void discard_staged_density() noexcept { pending_density_valid_ = false; }
    void reset_history() noexcept;

    /// @brief Max absolute packed-density change of this iteration.
    /// @return |ΔP|, or +∞ before `scf_density`.
    [[nodiscard]] const double& density_residual() const { return scf_delta_; }

    /// @brief Absolute total-energy change of this iteration [eV].
    /// @return |ΔE| [eV], or +∞ before `scf_check`.
    [[nodiscard]] const double& energy_residual() const { return scf_energy_delta_; }

    /// @brief Max |F P - P F| of the last Fock build [eV]; the DIIS residual.
    /// @return Commutator norm, or +∞ before the first `scf_fock`.
    [[nodiscard]] double commutator_residual() const { return scf_commutator_; }

    /// @brief Mutable result of the SCF in progress or just finished.
    ATV::semiempirical::NDDOResult& result() { return result_; }

    /// @brief Analytic nuclear forces [eV/Å] at the last converged SCF density.
    /// @param frame Geometry matching that SCF. Frame outputs are not modified.
    /// @return Method result with equal-and-opposite pair forces accumulated.
    /// @throws std::runtime_error for missing convergence, wrong atom count,
    /// or a non-finite derivative.
    ATV::semiempirical::NDDOResult& compute_forces(cpu::Frame& frame);

    [[nodiscard]] const ATV::semiempirical::NDDOResult& last_result() const { return result_; }
    [[nodiscard]] const NDDOSystem& system() const { return system_; }
    [[nodiscard]] const NDDOScfState& state() const { return state_; }
    [[nodiscard]] bool built() const noexcept { return built_; }
    [[nodiscard]] bool has_density() const noexcept { return has_density_; }

  protected:
    void validate_supported_atoms_(const cpu::Frame& frame) const;

  private:
    void require_contacts_(const cpu::Frame& frame) const;
    /// Per-thread force workspace, retained across force evaluations.
    struct ForceThread
    {
        NDDOSystem pair;
        std::vector<double> forces;
    };
    [[nodiscard]] int force_thread_count_() const noexcept;
    [[nodiscard]] int dense_thread_count_() const noexcept;
    /// F(P) of the current SCF density, from cached two-center blocks.
    void build_scf_focks_();
    double commutator_(const std::vector<double>& fock, const std::vector<double>& density, double* error);
    /// Pulay DIIS on F(P): fills `scf_fock_diis_` and the commutator norm.
    void extrapolate_fock_();
    /// Density for the gradient; `trial` stores it when it is not the SCF one.
    const std::vector<double>& relaxed_projector_(std::vector<double>& trial);
    /// One (i, j) pair's fixed-density gradient added into `forces`.
    void accumulate_pair_force_(int i, int j, const std::array<const StorageReal*, 3>& coordinates,
                                const std::vector<double>& projector, NDDOSystem& pair,
                                std::vector<double>& forces) const;

    bool sto6g_;
    bool built_ = false;
    bool has_density_ = false;
    int n_atoms_ = 0;
    NDDOSystem system_;
    NDDOScfState state_;
    ATV::semiempirical::NDDOResult result_;
    // Per-thread workspace is retained; no per-pair vectors are constructed.
    std::vector<ForceThread> force_threads_;
    std::vector<double> force_scratch_;
    std::vector<double> density_;
    std::vector<double> spin_density_;
    std::vector<double> pending_density_, pending_spin_density_;
    bool pending_density_valid_ = false;

    const StorageReal* scf_x_ = nullptr;
    const StorageReal* scf_y_ = nullptr;
    const StorageReal* scf_z_ = nullptr;
    std::vector<double> scf_hcore_;
    double scf_nuc_ev_ = 0.0;
    std::vector<double> scf_density_;
    // Accepted and staged history stores total and alpha, hence beta = total - alpha.
    std::vector<double> scf_spin_; // alpha (half the total for RHF)
    bool unrestricted_ = false;
    std::vector<double> beta_density_, beta_coeff_, beta_fock_, beta_trial_;
    std::vector<double> scf_fock_;
    /// DIIS-extrapolated Fock that the next diagonalization uses.
    std::vector<double> scf_fock_diis_;
    std::vector<double> scf_coeff_;
    /// Pulay history: packed F(P), strict-lower commutators and their Gram.
    static constexpr int kDiisVectors = 6;
    std::array<std::vector<double>, kDiisVectors> diis_fock_, diis_error_, beta_history_;
    std::array<double, std::size_t{kDiisVectors} * kDiisVectors> diis_gram_{};
    int diis_count_ = 0, diis_next_ = 0;
    std::vector<double> diis_f_, diis_p_, diis_fp_; ///< Dense n x n scratch.
    double scf_commutator_ = 0.0;
    NDDODiagonalizer diagonalizer_;
    NDDOFockBuilder fock_builder_;
    std::vector<NDDOOneCenterIntegrals> one_center_;
    NDDODensityBuilder density_builder_;
    double scf_delta_ = 0.0;
    double scf_energy_delta_ = 0.0;
    double scf_prev_energy_ev_ = 0.0;
    int scf_iter_ = 0;
};

} // namespace ATV::cpu::semiempirical
