/// @file cuda/dynamics/fix_addforce.cuh
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::md {

/// @brief Add a constant force to one atom type in an orthorhombic cell.
/// The potential is minus the force dotted with the unwrapped position.
/// The bias contributes no virial.
class FixAddForce : public cuda::Potential {
  public:
    /// @brief Select the force and the target atom type.
    /// @param Fx Force along x [run force units].
    /// @param Fy Force along y [run force units].
    /// @param Fz Force along z [run force units].
    /// @param type_id Force-field type matching kAtom_type.
    FixAddForce(double Fx, double Fy, double Fz, int type_id) noexcept
        : Fx(Fx), Fy(Fy), Fz(Fz), type_id(type_id) {}

    double Fx, Fy, Fz; ///< Force components [run force units].
    int type_id;       ///< Selected force-field type.

    std::string name() const override { return "fix_addforce"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Account for the post-force bias with other modifiers.
    /// @return ProfileCategory::modify.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    bool graph_capturable() const override { return true; }
    /// @brief Track edits to the captured arguments and cached initial force.
    /// @return Stable generation until the next observed edit.
    std::uint64_t graph_epoch() const override;
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes,
                           const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

  private:
    mutable ATV::internal::ForceArgumentRevision revision_;
};

} // namespace ATV::cuda::md
