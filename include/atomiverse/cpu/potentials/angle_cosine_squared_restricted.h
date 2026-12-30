#pragma once

#include <span>
#include <string>
#include <vector>

#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::cpu
{

/// @brief Per-type energy K (cos θ − cos θ₀)² / sin² θ on Frame angle triples.
/// Zero-length legs, collinear legs and cosines rounded to ±1 are singular.
class AngleCosineSquaredRestricted final : public Angle
{
  public:
    /// @brief Store one finite coefficient pair per zero-based type.
    /// @param K Stiffnesses in run energy units, including the conventional half factor.
    /// @param theta0 Equilibrium angles in radians.
    /// @throws std::invalid_argument for empty, unequal or nonfinite tables.
    AngleCosineSquaredRestricted(std::vector<double> K, std::vector<double> theta0);

    /// @brief Read the stiffness table.
    /// @return Per-type energies in run units.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }
    /// @brief Read the original angles before cosine projection.
    /// @return Per-type equilibrium angles in radians.
    [[nodiscard]] const std::vector<double>& theta0() const { return theta0_; }

    /// @brief Identify the angle style.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "cosine_squared_restricted_angle"; }

    /// @brief Declare ghost endpoint reads and force reductions.
    /// @return Positions, tags and forces for the resolved endpoints.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }

    /// @brief Reserve angle tuples and force scratch.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Execution services.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> K_, theta0_, cos0_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
