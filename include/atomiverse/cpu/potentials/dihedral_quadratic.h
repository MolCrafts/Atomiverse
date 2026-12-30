#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"

#include <vector>

namespace ATV::cpu
{
/// @brief Proper torsion with energy K (φ − φ₀)² and cis at zero.
/// Correct the signed difference by one turn outside [−π, π], retaining both ties.
class DihedralQuadratic final : public Dihedral
{
  public:
    /// @brief Supply a coefficient pair for each zero-based dihedral type.
    /// @param K Nonnegative stiffnesses [run energy/rad²], including the harmonic prefactor.
    /// @param phi0 Equilibrium angles [rad].
    DihedralQuadratic(const std::vector<double>& K, const std::vector<double>& phi0);
    /// @brief Read the stiffnesses in dihedral type order.
    /// @return A copy of K [run energy/rad²], including zeros for disabled types.
    [[nodiscard]] std::vector<double> K() const;
    /// @brief Read the equilibrium angles in dihedral type order.
    /// @return A copy of the supplied phi0 [rad] without wrapping.
    [[nodiscard]] std::vector<double> phi0() const;
    /// @brief Identify the potential in profiles.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "quadratic_dihedral"; }
    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Release the tuple cache.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Coefficient
    {
        double stiffness, phi0;
    };
    std::vector<Coefficient> coefficients_;
    md::BondedTupleCache cache_;
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
