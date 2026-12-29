#pragma once

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{
class RHF;

/// @brief Occupied spatial matrix elements (ij|kl) in chemists' order.
struct F12PairResult
{
    /// @brief Positive Slater geminal exp(-ζr₁₂) [dimensionless].
    xt::xtensor<double, 4> slater;
    /// @brief Positive Yukawa operator exp(-ζr₁₂)/r₁₂ [Hartree].
    xt::xtensor<double, 4> yukawa;
};

/// @brief Two unscaled pair operators on a converged molecular RHF reference.
class F12Pairs
{
  public:
    /// @brief Bind the reference without copying it.
    /// @param rhf Reference that must outlive this analysis.
    /// @param zeta Finite positive exponent [Bohr⁻¹].
    F12Pairs(const RHF& rhf, double zeta);
    /// @brief Return the common exponent.
    /// @return Exponent [Bohr⁻¹].
    [[nodiscard]] double zeta() const { return zeta_; }
    /// @brief Read the latest converged determinant with integer occupations.
    /// @return Two owned tensors with four occupied indices, without changing the Frame.
    [[nodiscard]] F12PairResult run() const;

  private:
    const RHF& rhf_;
    double zeta_;
};
} // namespace ATV::cpu::scf
