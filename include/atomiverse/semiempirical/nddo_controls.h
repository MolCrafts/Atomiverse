/// @file semiempirical/nddo_controls.h
/// @brief Molecular state and SCF controls that every NDDO method has.
#pragma once

#include <optional>

#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::semiempirical
{

/// @brief Charge, multiplicity, tolerances and iteration cap of an NDDO method.
///
/// Public base of AM1, RM1, MNDO and PM3 on both backends.
class NddoControls
{
  public:
    /// @param method Parameter set, which also names the class in errors.
    /// @param charge Total molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1.
    NddoControls(SemiEmpiricalMethod method, int charge, int multiplicity)
        : method_(method), charge_(charge), multiplicity_(multiplicity)
    {
    }

    /// @brief Parameter set.
    /// @return The fitted Hamiltonian.
    [[nodiscard]] SemiEmpiricalMethod method() const { return method_; }
    /// @brief Total molecular charge.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Set when the SCF counts as converged. Both residuals must pass.
    /// @param density_tol Largest accepted change of a density matrix element
    ///        (dimensionless), finite and > 0. Default 1e-8.
    /// @param energy_tol Largest accepted energy change [eV], finite and > 0.
    ///        Unset: `density_tol` / 100, but not below 1e-10 eV, where
    ///        rounding of the total energy begins.
    /// @throws std::invalid_argument when a value is out of range.
    void set_convergence(double density_tol, std::optional<double> energy_tol = {});
    /// @brief Density tolerance of the solve.
    /// @return Tolerance (dimensionless). An open shell uses at most 1e-13,
    ///         because its forces are linear in the density error.
    [[nodiscard]] double density_tol() const;
    /// @brief Energy tolerance of the solve.
    /// @return Tolerance [eV].
    [[nodiscard]] double energy_tol() const;

    /// @brief Set the iteration cap. A solve that reaches it throws.
    /// @param max_iter Iterations, >= 1. Default 200.
    /// @throws std::invalid_argument when `max_iter` is below 1.
    void set_max_iter(int max_iter);
    /// @brief Iteration cap.
    /// @return Iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

  private:
    SemiEmpiricalMethod method_;
    int charge_;
    int multiplicity_;
    int max_iter_ = 200;
    double density_tol_ = 1e-8;
    std::optional<double> energy_tol_;
};

} // namespace ATV::semiempirical
