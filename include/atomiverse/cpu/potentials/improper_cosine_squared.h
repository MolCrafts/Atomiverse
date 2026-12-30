#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/improper.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ATV::cpu
{
/// @brief Cosine-squared improper on the directed outer bonds I→J and K→L.
///
/// For their unsigned angle θ and phase δ, q = cos(θ − δ) and U = K q²/2.
/// If roundoff takes |cos θ| above 1, its magnitude is reduced by 0.001
/// before computing q. Exact endpoints are unchanged. Even at zero phase
/// this can lower U from K/2 to about 0.998001 K/2 for collinear bonds.
/// The force law is −K q ∇cos θ. For nonzero phase it generally differs
/// from −∇U. Both bonds must have nonzero length in the images nearest J.
class ImproperCosineSquared final : public Improper
{
  public:
    /// @brief Set equal-length, nonempty tables indexed by zero-based improper type.
    /// @param K Finite amplitudes [run energy].
    /// @param chi0 Finite phase shifts δ [radians].
    ImproperCosineSquared(std::vector<double> K, std::vector<double> chi0);

    /// @brief Read the amplitudes.
    /// @return K per type [run energy].
    [[nodiscard]] const auto& K() const noexcept { return k_; }
    /// @brief Read the phase shifts.
    /// @return δ per type [radians].
    [[nodiscard]] const auto& chi0() const noexcept { return chi0_; }
    /// @brief Identify the evaluator in profiles.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "cosine_squared_improper"; }
    /// @brief Resolve tuple partners by tag.
    /// @return True to request the Frame tag index.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    /// @brief Read ghost positions and tags and return forces to their owners.
    /// @return Engine ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }

    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Phase
    {
        double cosine, sine;
    };
    std::vector<double> k_, chi0_;
    std::vector<Phase> phases_;
    md::BondedTupleCache cache_;

    std::string_view resolve(const LaunchContext& ctx);
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
