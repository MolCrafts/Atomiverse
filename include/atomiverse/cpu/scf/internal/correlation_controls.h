/// @file cpu/scf/internal/correlation_controls.h
/// @brief Parameters that several correlation methods share, on CPU and CUDA.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::cpu::scf::internal
{

/// Maximum number of determinants in a dense CI calculation.
inline constexpr int max_ci_determinants = 2000;

/// @brief Check a root request against the dense cap or a known sector dimension.
inline void check_ci_states(int n_states, long long dimension = max_ci_determinants)
{
    if (n_states < 1 || n_states > dimension)
        throw std::invalid_argument("CI: n_states must be between 1 and " + std::to_string(dimension));
}

/// @brief Refuse a negative count of frozen orbitals.
/// @param method Class name for the message.
/// @param frozen Lowest occupied spatial orbitals left out of the correlation.
inline void check_frozen(const char* method, int frozen)
{
    if (frozen < 0)
        throw std::invalid_argument(std::string(method) + ": frozen must be >= 0");
}

/// @brief Refuse spin-component scales that are not finite.
/// @param method Class name for the message.
/// @param opposite Opposite-spin scale (dimensionless).
/// @param same Same-spin scale (dimensionless).
inline void check_spin_scaling(const char* method, double opposite, double same)
{
    if (!std::isfinite(opposite) || !std::isfinite(same))
        throw std::invalid_argument(std::string(method) + ": os_scale and ss_scale must be finite");
}

/// @brief Refuse a tolerance that is not finite and positive.
/// @param method Class name for the message.
/// @param tol Tolerance in the unit of the method's residual.
inline void check_tolerance(const char* method, double tol)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument(std::string(method) + ": tol must be finite and > 0");
}

/// @brief Refuse an iteration cap below one.
/// @param method Class name for the message.
/// @param max_iter Largest number of iterations.
inline void check_max_iter(const char* method, int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument(std::string(method) + ": max_iter must be >= 1");
}

/// @brief Convergence settings of a coupled-cluster amplitude iteration.
class AmplitudeIteration
{
  public:
    /// @brief Longest amplitude history that DIIS keeps.
    static constexpr int max_diis_history = 8;

    /// @brief Set the tolerance on the amplitude increment.
    /// @param tol Bound (> 0, dimensionless, default 1e-10) on max|Δt| of a
    ///        closed shell, or on the packed Euclidean norm of UCCSD, which
    ///        also needs |ΔE| < 1e-12 Ha.
    void set_convergence(double tol)
    {
        check_tolerance(method_, tol);
        tol_ = tol;
    }
    /// @brief Set the iteration cap.
    /// @param max_iter Largest number of amplitude updates (>= 1, default 100).
    void set_max_iter(int max_iter)
    {
        check_max_iter(method_, max_iter);
        max_iter_ = max_iter;
    }
    /// @brief Set the DIIS extrapolation of the amplitudes.
    /// @param history Stored vectors (0 to 8, default 8). 0 keeps the plain
    ///        Jacobi updates, which have the same fixed point.
    void set_diis(int history)
    {
        if (history < 0 || history > max_diis_history)
            throw std::invalid_argument(std::string(method_) + ": the DIIS history must be 0 to 8");
        diis_history_ = history;
    }

    /// @brief Tolerance on the amplitude increment (dimensionless).
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Stored DIIS vectors, 0 without extrapolation.
    [[nodiscard]] int diis_history() const { return diis_history_; }

  protected:
    /// @param method Class name for the messages (a string literal).
    explicit AmplitudeIteration(const char* method) : method_(method) {}
    ~AmplitudeIteration() = default;
    AmplitudeIteration(const AmplitudeIteration&) = default;
    AmplitudeIteration(AmplitudeIteration&&) = default;
    AmplitudeIteration& operator=(const AmplitudeIteration&) = default;
    AmplitudeIteration& operator=(AmplitudeIteration&&) = default;

  private:
    const char* method_;
    double tol_ = 1e-10;
    int max_iter_ = 100;
    int diis_history_ = max_diis_history;
};

} // namespace ATV::cpu::scf::internal
