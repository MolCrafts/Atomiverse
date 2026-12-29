#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <string>
#include <string_view>
#include <vector>

namespace ATV::cpu
{
/// @brief Harmonic bond in squared distance, E = K (r² − r₀²)².
///
/// Supply K = k/4 for parameters defined with a quarter prefactor. The force
/// vanishes both at equilibrium and at coincidence, where E = K r₀⁴.
class BondSquaredDistance final : public Bond
{
  public:
    /// @brief Index both nonempty tables by raw zero-based bond type.
    /// @param K Finite coefficients [energy/length⁴] in run units.
    /// @param r0 Nonnegative equilibrium distances [length] in run units.
    /// @throws std::invalid_argument for mismatched tables or nonfinite coefficients or squared lengths.
    BondSquaredDistance(const std::vector<double>& K, const std::vector<double>& r0);

    /// @brief Component identifier.
    /// @return The squared-distance bond style name.
    [[nodiscard]] std::string name() const override { return "squared_distance_bond"; }

    /// @brief Reserve resolved tuples and force buffers.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;

    /// @brief Release resolved tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Coeff
    {
        double k;
        double r0_squared;
    };
    std::vector<Coeff> coeffs_;
    md::BondedTupleCache cache_;

    std::string_view resolve_bonds(const LaunchContext& ctx);
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
