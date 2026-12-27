#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md {

/// @brief Uniform gravity on all owned atoms, using stored positions for energy.
class FixGravity final : public Bias {
  public:
    /// @brief Normalize a finite nonzero direction once.
    /// @param magnitude Signed field strength [run force / mass].
    /// @param dx Dimensionless x direction.
    /// @param dy Dimensionless y direction.
    /// @param dz Dimensionless z direction.
    FixGravity(double magnitude, double dx, double dy, double dz);

    /// @brief Identify this bias.
    /// @return Component name.
    std::string name() const override { return "fix_gravity"; }

    /// @brief Schedule after the ordinary force evaluation.
    /// @return MD phase and order.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Detect assignment to a borrowed field.
    /// @return Generation of the effective force per mass.
    std::uint64_t force_revision() const override {
        return revision_.observe(bx_, by_, bz_);
    }

    /// @brief Seed the first Verlet kick.
    /// @param ctx Initial force evaluation.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief Accumulate potential energy and requested forces.
    /// @param ctx Current force evaluation.
    void launch(const LaunchContext& ctx) override;

    /// @brief Read the most recent gravitational contribution.
    /// @return Local potential energy in run units, initially zero.
    double last_energy() const noexcept { return last_energy_; }

  private:
    double bx_, by_, bz_;
    double last_energy_ = 0;
    mutable ATV::internal::ForceArgumentRevision revision_;
};

} // namespace ATV::cpu::md
