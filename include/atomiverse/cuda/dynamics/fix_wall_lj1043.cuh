/// @file cuda/dynamics/fix_wall_lj1043.cuh
/// @brief CUDA planar Steele wall.
#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::md
{
namespace internal
{
struct SteeleRecord;
}

/// @brief Steele 10-4-3 wall with the cutoff convention of cpu::md::FixWallLJ1043.
/// A contact at or behind the plane suppresses the wall contribution and
/// raises std::runtime_error at retrieval, reporting the first failed launch.
class FixWallLJ1043 : public cuda::Potential
{
  public:
    /// @brief Construct a fixed planar wall.
    /// @param axis Normal direction (0=x, 1=y, 2=z).
    /// @param side Low (-1) or high (+1) face.
    /// @param wall_pos Plane coordinate [Å].
    /// @param epsilon Well depth [eV].
    /// @param sigma Length [Å].
    /// @param cutoff Maximum separation [Å], inclusive.
    FixWallLJ1043(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff);

    [[nodiscard]] int axis() const noexcept { return axis_; }            ///< Normal: 0 = x, 1 = y, 2 = z.
    [[nodiscard]] int side() const noexcept { return side_; }            ///< -1 = lo, +1 = hi.
    [[nodiscard]] double wall_pos() const noexcept { return wall_pos_; } ///< Plane coordinate [Å].
    [[nodiscard]] double epsilon() const noexcept { return epsilon_; }   ///< Well depth [eV].
    [[nodiscard]] double sigma() const noexcept { return sigma_; }       ///< Length [Å].
    [[nodiscard]] double cutoff() const noexcept { return cutoff_; }     ///< Interaction cutoff [Å].

    [[nodiscard]] std::string name() const override { return "fix_wall_lj1043"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    void build(const BuildContext& /*ctx*/) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Read the wall contribution after retrieval.
    /// @return Energy written on the last successful launch [eV].
    [[nodiscard]] double last_energy() const noexcept { return last_u_; }

  private:
    int axis_;
    int side_;
    double wall_pos_;
    double epsilon_;
    double sigma_;
    double cutoff_;
    internal::SteeleRecord* record_ = nullptr;
    double last_u_ = 0;
};
} // namespace ATV::cuda::md
