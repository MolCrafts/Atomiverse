/// @file cuda/dynamics/fix_spring_self.cuh
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"

namespace ATV::cuda::md {

namespace internal {
struct SpringOrigin {
    std::int64_t tag;
    double r[3];
    bool selected;
};
} // namespace internal

/// @brief Harmonic springs to individual initial unwrapped positions.
///
/// Selection and origins persist across continued Verlet runs. Each spring
/// contributes K |d|² / 2 to potential energy and no virial, where d is the
/// displacement projected onto the requested Cartesian axes.
class FixSpringSelf final : public cuda::Potential {
  public:
    /// @brief Define the springs for one live trajectory.
    /// @param K Positive stiffness [run energy / length²].
    /// @param direction Cartesian axes (xyz, xy, xz, yz, x, y or z).
    /// @param type_id Initial Frame atom type, or all atoms if omitted.
    FixSpringSelf(double K, std::string direction = "xyz",
                  std::optional<int> type_id = std::nullopt);

    /// @brief Identify the component.
    /// @return Diagnostic name.
    std::string name() const override { return "fix_spring_self"; }
    /// @brief Schedule after physical forces.
    /// @return Verlet post-force binding.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, 100)};
    }
    bool graph_capturable() const override { return true; }
    std::uint64_t graph_epoch() const override { return epoch_; }
    bool supports_input_changes(InputChange) const override { return true; }
    void invalidate_inputs(InputChange, const BuildContext&) override;
    void on_retrieve(const BuildContext&) override;
    /// @brief Snapshot selected unwrapped positions.
    /// @param ctx Initial Frame and runtime.
    void build(const BuildContext& ctx) override;
    /// @brief Include springs in the initial kick.
    /// @param ctx Force evaluation context.
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    /// @brief Accumulate spring energy and requested forces.
    /// @param ctx Current Frame and force request.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the trajectory's references.
    /// @param ctx Ending run.
    void destroy(const DestroyContext& ctx) override;
    /// @brief Read the latest spring contribution.
    /// @return Energy in run units.
    double last_energy() const noexcept { return energy_; }

  private:
    const double k_;
    const std::optional<int> type_;
    const std::array<bool, 3> axes_;
    thrust::device_vector<internal::SpringOrigin> origins_;
    thrust::device_vector<std::int64_t> keys_;
    thrust::device_vector<int> sorted_, rows_;
    thrust::device_vector<double> sum_;
    std::uint64_t epoch_ = 0;
    double energy_ = 0;
};
} // namespace ATV::cuda::md
