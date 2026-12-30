/// @brief Stretch–stretch and stretch–bend interactions.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Couple two ordered minimum-image legs to each other and to the bend.
/// Both legs must be nonzero. Only the angular force uses a sine floor of 0.001.
class AngleCross final : public Angle
{
  public:
    /// @brief Supply finite tables in run units indexed by raw angle type.
    /// @param Kss Stretch–stretch coupling [energy/length²].
    /// @param Kbs0 First stretch–bend coupling [energy/(length rad)].
    /// @param Kbs1 Second stretch–bend coupling [energy/(length rad)].
    /// @param r00 Reference i–j length [length].
    /// @param r01 Reference k–j length [length].
    /// @param theta0 Reference angle [rad].
    AngleCross(std::vector<double> Kss, std::vector<double> Kbs0, std::vector<double> Kbs1, std::vector<double> r00,
               std::vector<double> r01, std::vector<double> theta0);

    /// @brief Read the Kss table by angle type.
    /// @return Stretch–stretch coupling [energy/length²].
    [[nodiscard]] const std::vector<double>& Kss() const { return Kss_; }
    /// @brief Read the Kbs0 table by angle type.
    /// @return First stretch–bend coupling [energy/(length rad)].
    [[nodiscard]] const std::vector<double>& Kbs0() const { return Kbs0_; }
    /// @brief Read the Kbs1 table by angle type.
    /// @return Second stretch–bend coupling [energy/(length rad)].
    [[nodiscard]] const std::vector<double>& Kbs1() const { return Kbs1_; }
    /// @brief Read the r00 table by angle type.
    /// @return Reference i–j length [length].
    [[nodiscard]] const std::vector<double>& r00() const { return r00_; }
    /// @brief Read the r01 table by angle type.
    /// @return Reference k–j length [length].
    [[nodiscard]] const std::vector<double>& r01() const { return r01_; }
    /// @brief Read the theta0 table by angle type.
    /// @return Reference angle [rad].
    [[nodiscard]] const std::vector<double>& theta0() const { return theta0_; }

    /// @brief Identify the component.
    /// @return The cross angle style name.
    [[nodiscard]] std::string name() const override { return "cross_angle"; }
    /// @brief Declare ghost positions and tags for angle endpoints and return forces to their owners.
    /// @return The engine halo fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }

    /// @brief Reserve angle tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate cached topology.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> Kss_, Kbs0_, Kbs1_, r00_, r01_, theta0_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
