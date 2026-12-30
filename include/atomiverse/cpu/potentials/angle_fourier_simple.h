/// @brief Single Fourier mode on minimum-image angle legs.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <array>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Per-type K(1 + C cos(nθ)) for a real order n and θ in [0, π].
/// Both legs must be nonzero. A nonconstant fractional mode at π has no Cartesian gradient.
class AngleFourierSimple final : public Angle
{
  public:
    /// @brief Set one finite triple per zero-based angle type.
    /// @param K Energy scales in run units.
    /// @param C Signed dimensionless amplitudes.
    /// @param n Dimensionless orders, including zero.
    /// @throws std::invalid_argument for empty, mismatched or nonfinite tables.
    AngleFourierSimple(const std::vector<double>& K, const std::vector<double>& C, const std::vector<double>& n);

    /// @brief Inspect the original coefficients.
    /// @return Rows of K (run energy units), C and n (dimensionless).
    [[nodiscard]] const auto& rows() const noexcept { return rows_; }

    /// @brief Identify this evaluator.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "fourier_simple_angle"; }

    /// @brief Reserve resolved tuples and force buffers.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<std::array<double, 3>> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
