/// @file cpu/scf/rhf.h
/// @brief Restricted Hartree–Fock (RHF) concrete mean-field method.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/scf/mean_field_method.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Restricted Hartree–Fock — a mean-field electronic-structure method
///        (a single Slater determinant in which every electron moves in the
///        averaged field of all the others) whose spin-up (α) and spin-down (β)
///        electrons share one common set of spatial orbitals: the closed-shell,
///        fully paired case.
class RHF : public MeanFieldMethod<RHF>
{
  public:
    /// @brief Construct RHF (automatic guess, no density damping).
    /// @param basis Basis set (e.g. `BasisSet::STO3G`).
    /// @param charge Molecular charge [e] (electrons = ΣZ − charge).
    /// @param tol Energy / residual tolerance [Ha] (see `set_convergence`).
    /// @param max_iter Maximum SCF iterations [dimensionless].
    explicit RHF(BasisSet basis, int charge = 0, double tol = 1e-9, int max_iter = 100);

    [[nodiscard]] std::string_view name() const { return "rhf"; }

    /// @brief Inspect the cold start without running SCF or changing the last result.
    /// @param frame Geometry in the Frame's length units.
    /// @param overlap Optional output for the dimensionless AO overlap matrix.
    /// @return Owned total density [electrons] in the working AO basis.
    [[nodiscard]] RealMatrix initial_density(const Frame& frame, RealMatrix* overlap = nullptr) const;

    /// @brief Resolve molecular orbitals in the specified real Abelian point group.
    /// Clears the solution and density history while retaining ASPC settings.
    /// @param group One of C1, Cs, Ci, C2, C2h, C2v, D2, D2h.
    /// @param irrep_electrons Fixed electron counts (even, including zero). Other irreps fill by energy.
    void set_symmetry(std::string group, std::map<std::string, int> irrep_electrons = {});
    /// @brief Disable symmetry and clear the solution and density history while retaining ASPC settings.
    void clear_symmetry();
    /// @brief Requested point group.
    /// @return Group name or no value when disabled.
    [[nodiscard]] std::optional<std::string> symmetry_group() const;
    /// @brief Fixed populations.
    /// @return Electron counts by constrained irrep.
    [[nodiscard]] std::map<std::string, int> irrep_electrons() const;
    /// @brief Converged populations.
    /// @return Electron counts by represented irrep.
    [[nodiscard]] std::map<std::string, int> irrep_populations() const;
    /// @brief Symmetries of converged orbitals.
    /// @return Irrep names in determinant column order.
    [[nodiscard]] std::vector<std::string> orbital_irreps() const;
    /// @brief Project AO coefficients into a converged irrep.
    /// @param name Represented irrep.
    /// @param occupied_only Restrict to occupied orbitals.
    /// @return Dimensionless matrix C Cᵀ S for the selected columns.
    [[nodiscard]] RealMatrix irrep_projector(const std::string& name, bool occupied_only = false) const;

    /// @brief Γ-point periodic RHF.
    ///
    /// Needs an orthorhombic Frame.box. J, K, S, T, V and E_nn share one truncated
    /// window of lattice images (no Ewald), so a cell larger than the reach of the
    /// Gaussian pairs gives the molecular result.
    /// @param enabled False (default) is the molecule.
    void set_periodic(bool enabled) { periodic_ = enabled; }
    /// @brief Whether the cell is periodic.
    [[nodiscard]] bool periodic() const { return periodic_; }

    /// @brief Set the convergence thresholds.
    /// @param tol Energy change |ΔE| between iterations [Hartree], > 0.
    /// @param residual Positive threshold for the DIIS error Frobenius norm [Hartree]. Defaults to sqrt(tol).
    /// @param density Frobenius norm of the change of the total AO density matrix
    ///        [electrons], > 0; no value leaves this test out.
    void set_convergence(double tol, std::optional<double> residual = {}, std::optional<double> density = {});
    /// @brief Density threshold [electrons], or no value.
    [[nodiscard]] std::optional<double> density_tol() const { return density_tol_; }

  protected:
    /// @brief Closed-shell occupation: n_alpha = n_beta = n_electrons / 2
    ///        (every occupied spatial orbital holds one α and one β electron).
    void resolve_occupation(int n_electrons) override;

  private:
    friend class MeanFieldMethod<RHF>;
    std::unique_ptr<internal::RhfSymmetry> symmetry_;
    const internal::RhfSymmetry& symmetry_result_() const;

    friend class Counterpoise;

    // Rows come from a validated partition or the saved caller state.
    void set_counterpoise_leg(int charge, std::vector<int> ghosts) noexcept
    {
        charge_ = charge;
        ghost_atoms_ = std::move(ghosts);
        reset_history();
    }

    bool periodic_ = false;
    std::optional<double> density_tol_;
};

} // namespace ATV::cpu::scf
