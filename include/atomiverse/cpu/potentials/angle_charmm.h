/// @brief CHARMM angle and Urey–Bradley spring.
/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {

/// @brief Per-type K(θ−θ₀)² + Kub(rᵢₖ−r₀)² on Frame angles.
/// Both springs include the conventional half factor in their coefficients.
/// The two minimum-image legs define the endpoint separation.
class AngleCharmm : public Potential {
  public:
    /// @brief Specify equally sized finite tables indexed from zero.
    /// @param K Bend stiffness [energy/rad²].
    /// @param theta0 Equilibrium angle [rad].
    /// @param Kub Endpoint stiffness [energy/length²].
    /// @param r0 Equilibrium endpoint distance [length].
    /// @throws std::invalid_argument for invalid or empty tables.
    AngleCharmm(std::vector<double> K, std::vector<double> theta0,
                std::vector<double> Kub, std::vector<double> r0);
    /// @brief Read the per-type bend stiffnesses.
    /// @return Coefficients in energy/rad².
    const std::vector<double>& K() const { return K_; }
    /// @brief Read the per-type equilibrium angles.
    /// @return Coefficients in radians.
    const std::vector<double>& theta0() const { return theta0_; }
    /// @brief Read the per-type endpoint stiffnesses.
    /// @return Coefficients in energy/length².
    const std::vector<double>& Kub() const { return Kub_; }
    /// @brief Read the per-type endpoint distances.
    /// @return Coefficients in length units.
    const std::vector<double>& r0() const { return r0_; }
    /// @brief Identify the component.
    /// @return Style name.
    std::string name() const override { return "charmm_angle"; }

    /// @brief Reserve tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release the tuple cache.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Report angle work as bonded interactions.
    /// @return The bonded profiling category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief Select the angle level for rRESPA.
    /// @return The angle force term.
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::angle;
    }
    /// @brief Both springs depend only on geometry.
    /// @return True for every trial.
    bool trial_invariant() const override { return true; }

    /// @brief Accumulate bend and endpoint spring contributions.
    /// @param ctx Launch context.
    /// @throws std::runtime_error on an angle type outside `[0, K.size())`.
    void launch(const LaunchContext& ctx) final;

  private:
    std::vector<double> K_, theta0_, Kub_, r0_;
    bool bend_ = false, ub_ = false;

    md::DropTally drops_;
    /// @brief Resolved-tuple cache; rebuilt on migration / halo full rebuild.
    md::BondedTupleCache cache_;
};

} // namespace cpu
} // namespace ATV
