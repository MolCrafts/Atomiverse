#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Exponentially shaped displaced cosine with a sine floor of 0.001.
class AngleCosineShiftExp final : public Angle
{
  public:
    /// @brief Supply equal-length finite tables indexed by raw angle type.
    /// @param Umin Well depths in run energy units.
    /// @param theta0 Reference angles in radians.
    /// @param a Signed dimensionless shapes. For |a| < 0.001 use the first-order expansion.
    /// @throws std::invalid_argument for empty, mismatched or nonfinite tables.
    AngleCosineShiftExp(std::vector<double> Umin, std::vector<double> theta0, std::vector<double> a);

    /// @brief Read the depth table.
    /// @return Well depths in run energy units.
    [[nodiscard]] const auto& Umin() const noexcept { return umin_; }
    /// @brief Read the reference angles.
    /// @return Per-type angles in radians.
    [[nodiscard]] const auto& theta0() const noexcept { return theta0_; }
    /// @brief Read the shaping parameters.
    /// @return Dimensionless shapes.
    [[nodiscard]] const auto& a() const noexcept { return a_; }
    /// @brief Identify the component.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "cosine_shift_exp_angle"; }
    /// @brief Reserve tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Coefficients
    {
        double cos0, sin0, shape, scale, base;
    };
    std::vector<double> umin_, theta0_, a_;
    std::vector<Coefficients> coeffs_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
