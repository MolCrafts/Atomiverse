/// @file cpu/potentials/angle_cosine_squared.h
/// @brief LAMMPS cosine/squared angle potential.
/// Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
/// src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
/// Copyright (2003) Sandia Corporation. GNU General Public License.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {

/// @brief Per-type energy K (cos θ − cos θ₀)² on Frame angle triples.
/// Nonzero collinear arms have zero force. A zero-length arm is invalid.
class AngleCosineSquared : public Potential {
  public:
    /// @brief Store one finite coefficient pair per zero-based type.
    /// @param K Stiffnesses in run energy units.
    /// @param theta0 Equilibrium angles in radians.
    /// @throws std::invalid_argument for empty, unequal or nonfinite tables.
    AngleCosineSquared(std::vector<double> K, std::vector<double> theta0);

    /// @brief Read the stiffness table.
    /// @return Per-type energies in run units.
    const std::vector<double>& K() const { return K_; }
    /// @brief Read the original angles before cosine projection.
    /// @return Per-type equilibrium angles in radians.
    const std::vector<double>& theta0() const { return theta0_; }

    /// @brief Identify the angle style.
    /// @return Component name.
    std::string name() const override { return "cosine_squared_angle"; }

    /// @brief Reserve force scratch.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples and report missing partners.
    /// @param ctx Execution services.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Group angle work with other bonded interactions.
    /// @return The bonded profiling category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief Select the angle level for rRESPA.
    /// @return The angle force term.
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::angle;
    }
    /// @brief The interaction depends only on geometry.
    /// @return True for every trial.
    bool trial_invariant() const override { return true; }

    /// @brief Accumulate the requested angle energy, forces and virial.
    /// @param ctx Frame and execution services.
    void launch(const LaunchContext& ctx) final;

  private:
    std::vector<double> K_, theta0_, cos0_;
    md::DropTally drops_;
    md::BondedTupleCache cache_;
};

} // namespace cpu
} // namespace ATV
