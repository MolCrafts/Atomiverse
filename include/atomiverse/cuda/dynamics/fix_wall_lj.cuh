/// @file cuda/dynamics/fix_wall_lj.cuh
/// @brief Fixed planar LJ walls for CUDA Evaluate and MD.
#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/core/wall_lj.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::md
{
namespace internal
{
struct WallRecord;
}

/// @brief Shifted planar wall with an exclusive cutoff. A contact suppresses
/// the entire face and raises a diagnostic at retrieval.
/// @tparam P Repulsive exponent (9 or 12).
template <int P>
class FixWallLJ final : public cuda::Potential
{
  public:
    /// @brief Construct one fixed face in run units.
    /// @param axis Normal dimension (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Finite plane coordinate [length].
    /// @param epsilon Positive potential scale [energy].
    /// @param sigma Positive LJ diameter [length].
    /// @param cutoff Positive interaction range [length].
    FixWallLJ(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff)
        : wall_(axis, side, wall_pos, epsilon, sigma, cutoff)
    {
    }

    /// @brief Identify the wall.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return wall_.name; }
    /// @brief Attribute wall work to the same category as CPU biases.
    /// @return ProfileCategory::modify.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Report graph support.
    /// @return True for these immutable parameters.
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Schedule after the ordinary force evaluation.
    /// @return MD post-force binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    /// @brief Allocate the device contact and reaction record.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Apply the face before the first MD kick.
    /// @param ctx Initial force stage.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Validate and apply the face to local atoms.
    /// @param ctx Requested outputs and execution stream.
    void launch(const LaunchContext& ctx) override;
    /// @brief Retrieve the last reaction or report the first contact.
    /// @param ctx Retrieval context.
    void on_retrieve(const BuildContext& ctx) override;
    /// @brief Release device storage.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Read the last successfully retrieved local reaction.
    /// @return Signed axial force on the face [energy/length].
    [[nodiscard]] double last_reaction() const noexcept { return reaction_; }

  private:
    const ATV::md::internal::WallLJ<P> wall_;
    internal::WallRecord* record_ = nullptr;
    double reaction_ = 0;
};

/// @brief Fixed LJ 9-3 wall.
using FixWallLJ93 = FixWallLJ<9>;
/// @brief Fixed LJ 12-6 wall.
using FixWallLJ126 = FixWallLJ<12>;
} // namespace ATV::cuda::md
