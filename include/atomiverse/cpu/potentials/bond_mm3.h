#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief MM3 bond stretch, U = K d² (1 − u + 7 u²/12), d = r − r₀, u = 2.55 d/Å.
///
/// Allinger, Yuh and Lii, JACS 111, 8551–8566 (1989). At coincidence the
/// energy is retained and the force and virial are zero.
class BondMM3 final : public Bond
{
  public:
    /// @brief Supply one row per raw bond type starting at zero.
    /// @param K Finite stiffnesses [energy/length²], including any harmonic half factor.
    /// @param r0 Finite nonnegative equilibrium distances [length] in run units.
    /// @throws std::invalid_argument for empty, mismatched or invalid tables.
    BondMM3(std::vector<double> K, std::vector<double> r0);

    /// @brief Read the stiffnesses in bond type order.
    /// @return K [energy/length²] in run units.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }

    /// @brief Read the equilibrium distances in bond type order.
    /// @return r0 [length] in run units.
    [[nodiscard]] const std::vector<double>& r0() const { return r0_; }

    /// @brief Identify the evaluator.
    /// @return The MM3 bond style name.
    [[nodiscard]] std::string name() const override { return "mm3_bond"; }

    /// @brief Convert the inverse angstrom scale and reserve topology and force storage.
    /// @param ctx Frame and runtime at setup.
    /// @throws std::invalid_argument if reduced units lack a physical reference.
    void build(const BuildContext& ctx) override;

    /// @brief Clear resolved bonds.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    std::vector<double> K_;
    std::vector<double> r0_;
    double a_{};
    md::BondedTupleCache cache_;

    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
