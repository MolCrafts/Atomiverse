/// @file cuda/dynamics/kinetic_energy.cuh
/// @brief md::KineticEnergy -- computes system kinetic energy from velocities.
///
/// KE [eV] = 0.5 * mvv2e * sum_i( mass_i * (vx_i^2 + vy_i^2 + vz_i^2) ).
///
/// Auto-binds to end_of_step (order -100, before user observers).
/// Accumulates into `frame.scalars->kinetic` AND
/// `frame.scalars->stress_kinetic[6]` (the Σ m·vα·vβ·mvv2e kinetic
/// stress tensor) on the steps where an operation can read them and on the
/// last step of a run (`Component::kinetic_access`). Reduction
/// is a CUB BlockReduce over the seven independent components.
///
/// Requires ZeroScalars (MD pre_force, order -999) to clear the
/// accumulators before this kernel atomic-adds.
///
/// @see ZeroScalars for the per-step scalar zeroing
/// @see Thermo for the component that reads frame.scalars->kinetic
#pragma once
#include "atomiverse/core/role.h"

#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief Computes kinetic energy: KE = 0.5 * mvv2e * sum(m_i * v_i^2) [eV].
///
/// Auto-binds to end_of_step at order -100 (after ZeroScalars at pre_force,
/// before user observers at order >= 0).
///
/// `provides_energy()` / `provides_force()` stay false: kinetic energy
/// is a structural diagnostic, not a plugin energy/force source, so
/// `cuda::md::MD` validation does not count it toward `require_force()`.
class KineticEnergy : public Component
{
  public:
    /// @brief A per-step observable reports under Modify, as the Observer Kind does.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Component name.
    /// @return "kinetic_energy".
    [[nodiscard]] std::string name() const override { return "kinetic_energy"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] KineticAccess kinetic_access() const override { return KineticAccess::accumulates; }
    [[nodiscard]] Role role() const override { return RoleFlag::FrameImmutable | RoleFlag::Deferred; }

    /// @brief Default bindings: end_of_step at order -100.
    /// @return Single binding to end_of_step.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -100)};
    }

    /// @brief Launch KE reduction kernel.
    /// @param ctx Launch context.
    void launch(const LaunchContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
};

} // namespace ATV::cuda::md
