/// @file cuda/dynamics/fix_addforce.cuh
#pragma once

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::md
{

/// @brief Add a constant force to one atom type in an orthorhombic cell.
/// The potential is minus the force dotted with the unwrapped position.
/// The bias contributes no virial.
class FixAddForce : public cuda::Potential
{
  public:
    /// @brief Select the force and the target atom type.
    /// @param Fx Force along x [run force units].
    /// @param Fy Force along y [run force units].
    /// @param Fz Force along z [run force units].
    /// @param type_id Force-field type matching kAtom_type.
    FixAddForce(double Fx, double Fy, double Fz, int type_id) : type_id_(type_id) { set_force(Fx, Fy, Fz); }

    /// @brief Replace the added force.
    /// @param Fx Component along x [run force units].
    /// @param Fy Component along y [run force units].
    /// @param Fz Component along z [run force units].
    void set_force(double Fx, double Fy, double Fz)
    {
        if (!std::isfinite(Fx) || !std::isfinite(Fy) || !std::isfinite(Fz))
            throw std::invalid_argument("FixAddForce: force Fx, Fy, Fz must be finite [run force units]");
        Fx_ = Fx;
        Fy_ = Fy;
        Fz_ = Fz;
    }
    /// @return Force component along x [run force units].
    [[nodiscard]] double Fx() const noexcept { return Fx_; }
    /// @return Force component along y [run force units].
    [[nodiscard]] double Fy() const noexcept { return Fy_; }
    /// @return Force component along z [run force units].
    [[nodiscard]] double Fz() const noexcept { return Fz_; }
    /// @return Selected atom type.
    [[nodiscard]] int type_id() const noexcept { return type_id_; }

    std::string name() const override { return "fix_addforce"; }
    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Account for the post-force bias with other modifiers.
    /// @return ProfileCategory::modify.
    ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    bool graph_capturable() const override { return true; }
    /// @brief Track edits to the captured arguments and cached initial force.
    /// @return Stable generation until the next observed edit.
    std::uint64_t graph_epoch() const override;
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

  private:
    double Fx_ = 0.0, Fy_ = 0.0, Fz_ = 0.0;
    int type_id_;
    mutable ATV::internal::ForceArgumentRevision revision_;
};

} // namespace ATV::cuda::md
