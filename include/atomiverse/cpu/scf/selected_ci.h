#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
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

namespace internal
{
inline constexpr int selected_ci_max_orbitals = 56;
inline constexpr int selected_ci_max_strings = 4096;

/// @brief Parameters of the adaptive CI, for the CPU and the CUDA class.
/// @tparam MaxSpace Largest Davidson basis of the backend.
template <int MaxSpace>
class AdaptiveSelection
{
  public:
    /// @brief Set which determinants enter and stay in the space.
    /// @param select_cutoff Integral times coefficient that adds a determinant
    ///        [Hartree] (>= 0, default 1e-3).
    /// @param ci_coeff_cutoff Norm over one spin below which a string is
    ///        dropped (0 to < 1, dimensionless, default 1e-4).
    void set_selection(double select_cutoff, double ci_coeff_cutoff)
    {
        if (!(select_cutoff >= 0) || !std::isfinite(select_cutoff))
            throw std::invalid_argument("SelectedCI: select_cutoff must be finite and >= 0");
        if (!(ci_coeff_cutoff >= 0 && ci_coeff_cutoff < 1))
            throw std::invalid_argument("SelectedCI: ci_coeff_cutoff must be in [0, 1)");
        select_cutoff_ = select_cutoff;
        ci_coeff_cutoff_ = ci_coeff_cutoff;
    }
    /// @brief Set the energy tolerance of the last diagonalization.
    /// @param tol Tolerance [Hartree] (0 < tol < 1, default 1e-12).
    void set_convergence(double tol)
    {
        if (!(tol > 0 && tol < 1))
            throw std::invalid_argument("SelectedCI: tol must be in (0, 1)");
        tol_ = tol;
    }
    /// @brief Set the looser tolerance of the solves between two selections.
    /// @param start Tolerance before the first solve [Hartree] (finite, > 0, default 3e-4).
    /// @param decay Factor per selection (0 < decay <= 1, default 0.3). It
    ///        stops at 100 times the final tolerance.
    void set_start_tolerance(double start, double decay)
    {
        if (!(start > 0) || !std::isfinite(start))
            throw std::invalid_argument("SelectedCI: the start tolerance must be finite and > 0");
        if (!(decay > 0 && decay <= 1))
            throw std::invalid_argument("SelectedCI: the tolerance decay must be in (0, 1]");
        start_tol_ = start;
        tol_decay_rate_ = decay;
    }
    /// @brief Set the Davidson subspace and its preconditioner.
    /// @param max_space Largest basis before a restart (2 to `MaxSpace`, default 12).
    /// @param level_shift Shift of the diagonal denominator [Hartree] (finite, > 0, default 1e-3).
    void set_davidson(int max_space, double level_shift)
    {
        if (max_space < 2 || max_space > MaxSpace)
            throw std::invalid_argument("SelectedCI: max_space must be 2 to " + std::to_string(MaxSpace));
        if (!(level_shift > 0) || !std::isfinite(level_shift))
            throw std::invalid_argument("SelectedCI: level_shift must be finite and > 0");
        max_space_ = max_space;
        level_shift_ = level_shift;
    }
    /// @brief Set the iteration cap of one diagonalization.
    /// @param max_iter Davidson iterations (>= 1, default 100).
    void set_max_iter(int max_iter)
    {
        // At most one adaptive solve per orbital plus the final solve share an int action counter.
        constexpr int cap = std::numeric_limits<int>::max() / (selected_ci_max_orbitals + 1);
        if (max_iter < 1 || max_iter > cap)
            throw std::invalid_argument("SelectedCI: max_iter must be 1 to " + std::to_string(cap));
        max_iter_ = max_iter;
    }
    /// @brief Set the capacity for the strings of one spin. Storage grows with its square.
    /// @param max_strings Capacity (1 to 4096, default 512).
    void set_max_strings(int max_strings)
    {
        if (max_strings < 1 || max_strings > selected_ci_max_strings)
            throw std::invalid_argument("SelectedCI: max_strings must be 1 to 4096");
        max_strings_ = max_strings;
    }

    /// @brief Threshold that adds a determinant [Hartree].
    [[nodiscard]] double select_cutoff() const { return select_cutoff_; }
    /// @brief Norm below which a string is dropped (dimensionless).
    [[nodiscard]] double ci_coeff_cutoff() const { return ci_coeff_cutoff_; }
    /// @brief Energy tolerance of the last diagonalization [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Tolerance before the first solve [Hartree].
    [[nodiscard]] double start_tol() const { return start_tol_; }
    /// @brief Tolerance factor per selection (dimensionless).
    [[nodiscard]] double tol_decay_rate() const { return tol_decay_rate_; }
    /// @brief Shift of the Davidson denominator [Hartree].
    [[nodiscard]] double level_shift() const { return level_shift_; }
    /// @brief Largest Davidson basis.
    [[nodiscard]] int max_space() const { return max_space_; }
    /// @brief Iteration cap of one diagonalization.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Capacity for the strings of one spin.
    [[nodiscard]] int max_strings() const { return max_strings_; }

  private:
    double select_cutoff_ = 1e-3;
    double ci_coeff_cutoff_ = 1e-4;
    double tol_ = 1e-12;
    double start_tol_ = 3e-4;
    double tol_decay_rate_ = 0.3;
    double level_shift_ = 1e-3;
    int max_space_ = 12;
    int max_iter_ = 100;
    int max_strings_ = 512;
};
} // namespace internal

/// @brief Variational selected CI for molecular closed-shell RHF, one root.
/// Supports up to 56 spatial orbitals with explicit Coulomb integrals.
class SelectedCI : public internal::AdaptiveSelection<1024>
{
  public:
    /// @brief Borrow the reference for the lifetime of this method.
    /// @param rhf Real closed-shell reference.
    explicit SelectedCI(RHF& rhf) : rhf_(rhf) {}
    /// @brief Solve and publish the correlated energy in the Frame's units.
    /// @param frame Molecular geometry and species in the run's units.
    /// @return Energies [Ha] and selected state. Throws on nonconvergence.
    SelectedCIResult calc_energy(Frame& frame);

  private:
    RHF& rhf_;
};
} // namespace ATV::cpu::scf
