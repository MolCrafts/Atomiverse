/// @brief Meltable wormlike chain bending.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Two-state bending free energy relative to a straight chain.
/// Both minimum-image legs must be nonzero. The reference temperature is fixed.
class AngleWormLikeChain final : public AnglePotential
{
  public:
    /// @brief Supply equal, nonempty finite tables indexed by zero-based angle type.
    /// @param K1 Intact bending stiffness [run energy].
    /// @param K2 Melted bending stiffness [run energy].
    /// @param mu Melting energy [run energy].
    /// @param temperature Positive reference temperature [run temperature].
    AngleWormLikeChain(std::vector<double> K1, std::vector<double> K2, std::vector<double> mu,
                       std::vector<double> temperature);

    /// @return Intact bending stiffnesses [run energy].
    [[nodiscard]] const auto& K1() const noexcept { return k1_; }
    /// @return Melted bending stiffnesses [run energy].
    [[nodiscard]] const auto& K2() const noexcept { return k2_; }
    /// @return Melting energies [run energy].
    [[nodiscard]] const auto& mu() const noexcept { return mu_; }
    /// @return Reference temperatures [run temperature].
    [[nodiscard]] const auto& temperature() const noexcept { return temperature_; }
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "mwlc_angle"; }
    /// @return Positions and tags read on ghosts and forces returned to owners.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Convert temperatures and reserve tuple and force storage.
    /// @param ctx Build context with run units.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate resolved angles.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Row
    {
        double k1, k2, offset1, offset2, tau, log_partition0;
    };
    std::vector<double> k1_, k2_, mu_, temperature_;
    std::vector<Row> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
