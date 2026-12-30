#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Nonlinear spring U = ε s²/(λ² − s²), s = r − r₀.
///
/// Rector, Van Swol and Henderson, Molecular Physics 82, 1009 (1994).
/// The physical interval is |s| < λ. Beyond either pole the same rational
/// law applies. Coincidence, poles and nonfinite results raise std::runtime_error.
class BondNonlinear final : public Bond
{
  public:
    /// @brief Set one row per zero-based bond type in run units.
    /// @param epsilon Finite energy scales [energy].
    /// @param r0 Finite nonnegative equilibrium distances [length].
    /// @param lambda Positive extension limits with finite nonzero squares [length].
    /// @throws std::invalid_argument for empty, mismatched or invalid tables.
    BondNonlinear(std::vector<double> epsilon, std::vector<double> r0, std::vector<double> lambda);

    /// @brief Read the energy scales.
    /// @return Per-type ε [energy].
    [[nodiscard]] const std::vector<double>& epsilon() const { return epsilon_; }

    /// @brief Read the equilibrium distances.
    /// @return Per-type r₀ [length].
    [[nodiscard]] const std::vector<double>& r0() const { return r0_; }

    /// @brief Read the extension limits.
    /// @return Per-type λ [length].
    [[nodiscard]] const std::vector<double>& lambda() const { return lambda_; }

    /// @brief Identify the evaluator.
    /// @return The nonlinear bond style name.
    [[nodiscard]] std::string name() const override { return "nonlinear_bond"; }

    /// @brief Read partner positions and tags and return forces to owners.
    /// @return The engine halo fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }

    /// @brief Reserve topology and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;

    /// @brief Release the Frame binding. Revalidate retained tuples on the next launch.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    std::vector<double> epsilon_;
    std::vector<double> r0_;
    std::vector<double> lambda_;
    std::vector<double> lambda_sq_;
    md::BondedTupleCache cache_;
    std::vector<TagInt> tags_;
    std::vector<int> counts_;
    std::vector<TagInt> partners_;
    std::vector<int> types_;

    std::size_t revalidate_bonds(const LaunchContext& ctx);
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
