/// @brief Displaced cosine bending on minimum-image angle legs.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Displaced cosine with a well depth (shift) or an amplitude (delta).
/// Both conventions floor the sine in the force denominator at 0.001.
/// Only shift also floors the sine in the energy.
class AngleCosineShift final : public Angle
{
  public:
    /// @brief Shift uses −U/2 (1 + cos(θ − θ₀)), delta uses K (1 − cos(θ − θ₀)) away from the floor.
    enum class Convention
    {
        shift,
        delta
    };

    /// @brief Set equal, nonempty coefficient tables indexed by raw angle type.
    /// @param scale Well depths U or amplitudes K in run energy units.
    /// @param theta0 Reference angles in radians.
    /// @param convention Interpretation of the scale and energy zero.
    /// @throws std::invalid_argument for invalid tables, nonfinite entries or an unknown convention.
    AngleCosineShift(std::vector<double> scale, std::vector<double> theta0, Convention convention = Convention::shift);

    /// @brief Read the input scales.
    /// @return Per-type U or K in run energy units.
    [[nodiscard]] const auto& scale() const noexcept { return scale_; }
    /// @brief Read the input angles.
    /// @return Per-type reference angles in radians.
    [[nodiscard]] const auto& theta0() const noexcept { return theta0_; }
    /// @brief Identify the parameter convention.
    /// @return The selected convention.
    [[nodiscard]] Convention convention() const noexcept { return convention_; }
    /// @brief Identify the component.
    /// @return Style name.
    [[nodiscard]] std::string name() const override
    {
        return convention_ == Convention::shift ? "cosine_shift_angle" : "cosine_delta_angle";
    }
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
        double amplitude, cos0, sin0;
    };
    std::vector<double> scale_, theta0_;
    Convention convention_;
    std::vector<Coefficients> coeffs_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
