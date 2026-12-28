#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include <cstdint>
#include <span>
#include <vector>

namespace ATV::cuda::scf
{
class SelectedCI;
}

namespace ATV::cpu::scf
{
class RHF;

/// @brief One variational ground state in an adaptive spin-string product.
struct SelectedCIResult
{
    double e_tot{};                ///< Total energy including nuclear repulsion and dispersion [Ha].
    double e_corr{};               ///< Total minus RHF energy [Ha].
    double residual{};             ///< Final Euclidean residual norm [Ha].
    int macrocycles{};             ///< Adaptive solves before the final solve.
    int matvecs{};                 ///< Hamiltonian applications across all solves.
    std::size_t workspace_bytes{}; ///< Reserved CI scratch and state [bytes].
    bool converged{};              ///< Final Davidson convergence.
    /// @brief Sorted alpha occupations, bit zero denotes the lowest MO.
    /// @return Alpha masks (dimensionless).
    [[nodiscard]] std::span<const std::uint64_t> alpha() const { return alpha_; }
    /// @brief Sorted beta occupations in the same orbital order.
    /// @return Beta masks (dimensionless).
    [[nodiscard]] std::span<const std::uint64_t> beta() const { return beta_; }
    /// @brief Normalized real amplitudes with contiguous beta indices.
    /// @return Coefficients (dimensionless).
    [[nodiscard]] std::span<const double> coefficients() const { return coefficients_; }

  private:
    friend class SelectedCI;
    /// @cond
    friend class ATV::cuda::scf::SelectedCI;
    /// @endcond
    void publish(Frame& frame, double reference_energy);
    std::vector<std::uint64_t> alpha_, beta_;
    std::vector<double> coefficients_;
};

/// @brief Variational selected CI for molecular closed-shell RHF, one root.
/// Supports up to 56 spatial orbitals with explicit Coulomb integrals.
class SelectedCI
{
  public:
    /// @brief Borrow the reference for the lifetime of this method.
    /// @param rhf Real closed-shell reference.
    explicit SelectedCI(RHF& rhf) : rhf_(rhf) {}
    double select_cutoff = 1e-3;   ///< Weighted integral threshold [Ha].
    double ci_coeff_cutoff = 1e-4; ///< Spin marginal norm threshold.
    double tol = 1e-12;            ///< Final Davidson energy tolerance [Ha].
    double start_tol = 3e-4;       ///< Initial adaptive tolerance [Ha].
    double tol_decay_rate = 0.3;   ///< Tolerance multiplier per macrocycle.
    double level_shift = 1e-3;     ///< Davidson denominator shift [Ha].
    int max_space = 12;            ///< Maximum Davidson basis dimension.
    int max_cycle = 100;           ///< Maximum iterations per diagonalization.
    /// @brief Capacity per spin (1–4096). Storage scales quadratically.
    int max_strings = 512;
    /// @brief Solve and publish the correlated energy in the Frame's units.
    /// @param frame Molecular geometry and species in the run's units.
    /// @return Energies [Ha] and selected state. Throws on nonconvergence.
    SelectedCIResult calc_energy(Frame& frame);

  private:
    RHF& rhf_;
};
} // namespace ATV::cpu::scf
