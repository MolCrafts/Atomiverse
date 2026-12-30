/// @file cpu/scf/uhf.h
/// @brief Unrestricted Hartree–Fock (UHF) concrete mean-field method.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/mean_field_method.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Unrestricted Hartree–Fock — the same mean-field, single-determinant
///        method as RHF but with independent spatial orbitals for the spin-up
///        (α) and spin-down (β) electrons, so open-shell / spin-polarized
///        systems (unequal α and β counts) are representable.
class UHF : public MeanFieldMethod<UHF>
{
  public:
    /// @brief Alpha (spin-up) electrons.
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief Beta (spin-down) electrons.
    [[nodiscard]] int n_beta() const { return n_beta_; }

    /// @brief Basis, α/β counts and molecular charge (Hcore guess, 0.7
    ///        density damping, DIIS 6 vectors from iteration 5).
    ///
    /// CUDA twin: `cuda::scf::UHF{basis, n_alpha, n_beta, charge}`.
    /// `n_alpha + n_beta` must equal ΣZ − charge; the integral build checks it.
    /// Post-HF, solvent, and the analytic Hessian stay off this class.
    ///
    /// @param basis Basis set (e.g. `BasisSet::STO3G`).
    /// @param n_alpha Spin-up electrons.
    /// @param n_beta Spin-down electrons.
    /// @param charge Molecular charge [e].
    /// @param tol Energy tolerance [Ha].
    /// @param max_iter Maximum SCF iterations [dimensionless].
    UHF(BasisSet basis, int n_alpha, int n_beta, int charge = 0, double tol = 1e-8, int max_iter = 100);

    [[nodiscard]] std::string_view name() const { return "uhf"; }

    /// @brief Occupied molecular orbitals in the raw contraction convention of OrbitalProjection.
    /// @param spin Alpha or beta channel of the converged determinant.
    /// @return Dimensionless AO by occupied matrix (per-spin occupations above one half).
    [[nodiscard]] RealMatrix occupied_coefficients(SlaterDeterminant::Spin spin) const;

    /// @brief Inspect the cold-start density before the first Fock build.
    /// Ignores history and leaves the last SCF result unchanged.
    /// @param frame Molecular geometry in the run's length units.
    /// @param overlap Optional output for the dimensionless native AO metric.
    /// @return Owned alpha and beta densities in native AO coordinates.
    SCFInitialGuess initial_density(const Frame& frame, RealMatrix* overlap = nullptr) const;

    /// @brief ΔSCF vertical excitation with MOM/IMOM occupation locking.
    ///
    /// Runs a ground-state UHF on `frame`, promotes one α electron from MO
    /// index `from` to virtual `to` via
    /// `SlaterDeterminant::with_occupation`, seeds the non-Aufbau density, and
    /// solves again with that occupation rule (default `IMOM`). Frame energy meta is left
    /// at the **excited** state; ground/excited Hartree energies and ΔE [eV]
    /// are on the return.
    ///
    /// @param frame Geometry [Å]; mutated only for energy meta on the
    ///              excited-state run.
    /// @param from  Occupied α MO index to depopulate (0-based; f=1).
    /// @param to    Virtual α MO index to populate (0-based; f=0).
    /// @param style `MomStyle::IMOM` (default) or `MomStyle::MOM`.
    /// @param guess Optional density guess for the ground-state UHF only.
    /// @return `DeltaScfResult` with e_ground / e_excited [Ha], delta_e_ev.
    /// @throws std::invalid_argument on invalid indices, counts or style.
    /// @throws std::runtime_error when either SCF does not converge.
    DeltaScfResult delta_scf(Frame& frame, int from, int to, MomStyle style = MomStyle::IMOM,
                             const SCFInitialGuess* guess = nullptr);

  private:
    friend class MeanFieldMethod<UHF>;
    // Nuclear charges lose the element of a ghost. Keep the basis elements
    // of the solved geometry for conversion to raw STO-3G contractions.
    std::vector<int> sto3g_basis_z_;
};

} // namespace ATV::cpu::scf
