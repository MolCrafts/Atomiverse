/// @file cpu/montecarlo/rigid_moves.h
/// @brief Symmetric Monte Carlo moves of whole bonded components.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/mover.h"

namespace ATV::cpu::mc
{
namespace internal
{
// Both proposals use the same spanning forest, image checks and rollback patch.
class RigidMove : public Mover
{
  public:
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    enum class Kind
    {
        Translation,
        Rotation
    };
    RigidMove(Kind kind, double limit);
    [[nodiscard]] double limit() const { return limit_; }
    void propose(const LaunchContext& ctx, std::size_t molecule, const Vec3& shift_or_axis, double angle);

  private:
    void partition_(const Frame& frame);
    bool unfold_(const Frame& frame, std::size_t molecule);
    [[nodiscard]] bool consistent_(const Frame& frame, const std::vector<Vec3>& wrapped) const;

    Kind kind_;
    bool active_ = false;
    double limit_;
    std::uint64_t epoch_{};
    struct Site
    {
        TagInt tag;
        TagInt parent;
    };
    std::vector<Site> sites_;
    std::vector<std::size_t> offsets_;
    std::vector<std::uint8_t> seen_;
    std::vector<int> rows_;
    std::vector<Vec3> source_, relative_, trial_, deltas_, points_;
    std::vector<std::array<ImageInt, 3>> images_;
};
} // namespace internal

/// @brief Translate one uniformly selected bonded component, leaving isolated atoms fixed.
/// Use a separate instance for each live chain.
class RigidTranslateMove final : public internal::RigidMove
{
  public:
    /// @brief Draw independent uniform shifts on each Cartesian axis.
    /// @param delta Positive finite displacement half-width in run length units.
    explicit RigidTranslateMove(double delta) : RigidMove(Kind::Translation, delta) {}
    /// @return Displacement half-width in run length units.
    [[nodiscard]] double delta() const { return limit(); }
    [[nodiscard]] std::string name() const override { return "rigid_translate"; }
};

/// @brief Rotate one uniformly selected bonded component about its mass center.
/// Unfolds minimum-image bonds independently of trajectory images. Supply
/// finite positive masses on bonded sites and rings with zero lattice winding.
/// Use a separate instance for each live chain.
class RigidRotateMove final : public internal::RigidMove
{
  public:
    /// @brief Draw an isotropic axis and a symmetric uniform rotation angle.
    /// @param max_angle Positive angular half-width in radians, at most pi.
    explicit RigidRotateMove(double max_angle) : RigidMove(Kind::Rotation, max_angle) {}
    /// @return Angular half-width in radians.
    [[nodiscard]] double max_angle() const { return limit(); }
    [[nodiscard]] std::string name() const override { return "rigid_rotate"; }
};
} // namespace ATV::cpu::mc
