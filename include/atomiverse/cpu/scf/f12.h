#pragma once

#include "atomiverse/cpu/scf/basis_set.h"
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

/// @brief Fixed-amplitude linear and bare kinetic pair contributions in Hartree.
struct F12PairTerms
{
    double yukawa;     ///< Bare linear term.
    double kinetic;    ///< Bare double commutator term.
    double orbital;    ///< Orbital projector correction to the linear term.
    double complement; ///< Complementary projector correction to the linear term.

    /// @brief Sum of the four contributions, excluding the other quadratic terms.
    /// @return Partial pair energy [Hartree].
    [[nodiscard]] double total() const { return yukawa + kinetic + orbital + complement; }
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
    /// @brief Contract the projected linear and bare kinetic terms for Cartesian molecular RHF.
    /// @param auxiliary Cartesian basis to project out of the orbital space [dimensionless].
    /// @return Ordered-pair sums [Hartree], not a complete correlation energy.
    [[nodiscard]] F12PairTerms pair_terms(BasisSet auxiliary) const;

  private:
    const RHF& rhf_;
    double zeta_;
};
} // namespace ATV::cpu::scf
