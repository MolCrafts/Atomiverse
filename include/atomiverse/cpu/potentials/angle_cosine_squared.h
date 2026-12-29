/// @file cpu/potentials/angle_cosine_squared.h
/// @brief Cosine-squared angle potential.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{

/// @brief Per-type energy K (cos θ − cos θ₀)² on Frame angle triples.
/// Nonzero collinear arms have zero force. A zero-length arm is invalid.
class AngleCosineSquared : public Potential
{
  public:
    /// @brief Store one finite coefficient pair per zero-based type.
    /// @param K Stiffnesses in run energy units.
    /// @param theta0 Equilibrium angles in radians.
    /// @throws std::invalid_argument for empty, unequal or nonfinite tables.
    AngleCosineSquared(std::vector<double> K, std::vector<double> theta0);

    /// @brief Read the stiffness table.
    /// @return Per-type energies in run units.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }
    /// @brief Read the original angles before cosine projection.
    /// @return Per-type equilibrium angles in radians.
    [[nodiscard]] const std::vector<double>& theta0() const { return theta0_; }

    /// @brief Identify the angle style.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "cosine_squared_angle"; }

    /// @brief Reserve force scratch.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples and report missing partners.
    /// @param ctx Execution services.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Group angle work with other bonded interactions.
    /// @return The bonded profiling category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Select the angle level for rRESPA.
    /// @return The angle force term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::angle; }
    /// @brief The interaction depends only on geometry.
    /// @return True for every trial.
    [[nodiscard]] bool trial_invariant() const override { return true; }

    /// @brief Accumulate the requested angle energy, forces and virial.
    /// @param ctx Frame and execution services.
    void launch(const LaunchContext& ctx) final;

  private:
    std::vector<double> K_, theta0_, cos0_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
