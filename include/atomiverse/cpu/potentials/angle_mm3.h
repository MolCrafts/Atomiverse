/// @brief MM3 anharmonic bending on two minimum-image legs.
#pragma once

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Sixth-order MM3 angle energy with an independently fitted angular force.
/// The force is nonconservative. Both legs must have nonzero length.
class AngleMM3 final : public Angle
{
  public:
    /// @brief Supply finite, equally sized tables indexed by raw angle type.
    /// @param K Quadratic coefficients [run energy/rad²], including the half factor.
    /// @param theta0 Equilibrium angles [rad].
    AngleMM3(std::vector<double> K, std::vector<double> theta0);

    /// @brief Read the quadratic coefficients in raw angle type order.
    /// @return Coefficients [run energy/rad²], including the half factor.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }
    /// @brief Read the equilibrium angles in raw angle type order.
    /// @return Equilibrium angles [rad].
    [[nodiscard]] const std::vector<double>& theta0() const { return theta0_; }

    /// @brief Identify the component.
    /// @return The MM3 angle style name.
    [[nodiscard]] std::string name() const override { return "mm3_angle"; }

    /// @brief Reserve angle tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate cached topology.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> K_, theta0_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
