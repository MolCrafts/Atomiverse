/// @file cpu/potentials/angle_dipole.h
/// @brief Orsi–Ding restraint of a permanent dipole relative to a bond.
#pragma once

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <string_view>

namespace ATV::cpu
{
/// @brief Restrain the moment on D toward the minimum-image direction D → R.
/// Each ordered angle (D,R,X) has a distinct dummy X. Only D receives
/// torque. The angle reports zero virial and omits energy for zero couples.
class AngleDipole final : public Potential
{
  public:
    /// @brief Set U = K (cos γ − cos γ₀)² by raw angle type.
    /// @param K Finite coefficients in run energy units.
    /// @param gamma0 Reference angles in radians, one per coefficient.
    AngleDipole(std::vector<double> K, std::vector<double> gamma0);
    /// @brief Read the stiffnesses.
    /// @return Coefficients in run energy units.
    [[nodiscard]] const auto& K() const noexcept { return K_; }
    /// @brief Read the input angles.
    /// @return Reference angles in radians.
    [[nodiscard]] const auto& gamma0() const noexcept { return gamma0_; }
    /// @brief Identify this restraint.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "dipole_angle"; }
    /// @brief Attribute the traversal to bonded work.
    /// @return Bonded category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Declare live moments and additive torques.
    /// @return Fields required for halo exchange.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Check moment storage and reserve tuples and reductions.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate energy and requested forces and torques.
    /// @param ctx Current frame and requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release resolved tuples and torque storage.
    /// @param ctx Execution services.
    void destroy(const DestroyContext& ctx) override;

  private:
    [[nodiscard]] std::string_view resolve_(const LaunchContext& ctx);
    std::vector<double> K_, gamma0_, cos0_;
    md::BondedTupleCache cache_;
    md::ChunkForces torques_;
};
} // namespace ATV::cpu
