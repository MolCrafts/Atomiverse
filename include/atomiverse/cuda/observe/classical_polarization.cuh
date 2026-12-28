#pragma once

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <array>

namespace ATV::cuda::md
{
namespace internal
{
struct PolarizationSample
{
    double mu[3], p[3];
};
} // namespace internal

/// @brief End-of-step polarization of owned charges in the current periodic cell.
/// Accessors report the most recently retrieved sample.
class ClassicalPolarization : public cuda::Observer
{
  public:
    [[nodiscard]] std::string name() const override { return "classical_polarization"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +50)};
    }
    void build(const BuildContext& ctx) override { moments_.prepare(ctx, true); }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) override { moments_.prepare(ctx, true); }
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& ctx) override { moments_.retrieve(ctx); }
    void destroy(const DestroyContext& ctx) override { moments_.release(ctx); }

    /// @brief Read the x polarization.
    /// @return Charge per area in run units.
    [[nodiscard]] double Px() const noexcept { return moments_.host().p[0]; }
    /// @brief Read the y polarization.
    /// @return Charge per area in run units.
    [[nodiscard]] double Py() const noexcept { return moments_.host().p[1]; }
    /// @brief Read the z polarization.
    /// @return Charge per area in run units.
    [[nodiscard]] double Pz() const noexcept { return moments_.host().p[2]; }
    /// @brief Read the polarization vector.
    /// @return Charge per area in run units.
    [[nodiscard]] std::array<double, 3> P() const noexcept { return {Px(), Py(), Pz()}; }
    /// @brief Read the itinerant dipole.
    /// @return Charge times unwrapped distance in run units.
    [[nodiscard]] std::array<double, 3> dipole() const noexcept
    {
        const auto& m = moments_.host().mu;
        return {m[0], m[1], m[2]};
    }

  private:
    internal::Polarization<internal::PolarizationSample> moments_;
};
} // namespace ATV::cuda::md
