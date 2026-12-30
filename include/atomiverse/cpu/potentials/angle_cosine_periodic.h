/// @brief Periodic cosine bending on minimum-image legs.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <span>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Periodic bend E = 2 C [1 − B (−1)ⁿ cos(nθ)] / n², including linear angles.
class AngleCosinePeriodic final : public Angle
{
  public:
    /// @brief Set equal, nonempty tables indexed by raw zero-based angle type.
    /// @param C Finite scales in run energy units.
    /// @param B Signs (+1 or −1).
    /// @param n Positive integer multiplicities.
    /// @throws std::invalid_argument if any table or entry is invalid.
    AngleCosinePeriodic(std::vector<double> C, std::vector<int> B, std::vector<int> n);

    /// @brief Read the scales.
    /// @return Per-type C in run energy units.
    [[nodiscard]] const auto& C() const noexcept { return scale_; }
    /// @brief Read the signs.
    /// @return Per-type B.
    [[nodiscard]] const auto& B() const noexcept { return sign_; }
    /// @brief Read the multiplicities.
    /// @return Per-type n.
    [[nodiscard]] const auto& n() const noexcept { return order_; }
    /// @brief Identify the component.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "cosine_periodic_angle"; }
    /// @brief Declare ghost inputs and reverse force contributions.
    /// @return Positions, tags and forces for the resolved angle endpoints.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Reserve tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> scale_;
    std::vector<int> sign_, order_;
    struct Coefficients
    {
        double amplitude, parity, order;
    };
    std::vector<Coefficients> coeffs_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
