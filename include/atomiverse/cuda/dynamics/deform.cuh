/// @file cuda/dynamics/deform.cuh
/// @brief Deform -- uniaxial strain deformation component (`remap x`).
///
/// Same API and step as `cpu::md::Deform`: the deformed axis's cell row and
/// every row's coordinate along that axis scale by `L_target / L_current`, so
/// fractional coordinates are preserved for tilted cells too. The reference
/// length is snapshotted from the live device cell on the first launch and
/// the scale is computed on the device from the current cell; the device step
/// supplies elapsed time during graph replay. CUDA-free header.
#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

namespace ATV::cuda::md
{

/// @brief Uniaxial constant-strain-rate deformation (mirrors
///        `cpu::md::Deform`).
///
/// Bound at `initial_integrate @ +200`, after the integrator's drift.
class Deform : public Component, public TimestepConsumer
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Per-axis strain mode.
    enum class Mode
    {
        /// Engineering strain `L = L0 (1 + R t)`.
        erate,
        /// True strain `L = L0 exp(R t)`.
        trate,
    };

    /// @param mode Strain mode.
    /// @param rate Strain rate `R` [inverse run time]; positive stretches.
    /// @param dt   Step in run time units when no integrator publishes one.
    /// @param axis Deformed axis: 0 = x, 1 = y, 2 = z.
    Deform(Mode mode, double rate, double dt, int axis = 0);
    ~Deform() override;
    Deform(const Deform&) = delete;
    Deform& operator=(const Deform&) = delete;
    Deform(Deform&&) noexcept;
    Deform& operator=(Deform&&) noexcept;

    /// @brief Participate in MD clock negotiation.
    /// @return This component.
    TimestepConsumer* as_timestep_consumer() override { return this; }
    /// @brief Allow standalone use with the constructor timestep.
    /// @return False.
    [[nodiscard]] bool timestep_required() const override { return false; }
    /// @brief Adopt the integrator clock before build.
    /// @param dt Step in run time units.
    void set_timestep(double dt) override
    {
        if (!std::isfinite(dt) || dt <= 0.0)
            throw std::invalid_argument("Deform: timestep must be finite and positive");
        dt_ = dt;
    }

    [[nodiscard]] bool changes_box(int /*unused*/) const override { return true; }
    [[nodiscard]] std::string name() const override { return "deform"; }
    [[nodiscard]] Role role() const override { return 0; }
    /// @brief The strain clock is the device step: replayable.
    [[nodiscard]] bool graph_capturable() const override { return true; }

    /// @brief Write-set: affine remap of coordinates as the box strains.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    /// @return Current strain rate `R` [inverse run time].
    [[nodiscard]] double rate() const noexcept { return rate_; }

    /// @return Strain mode.
    [[nodiscard]] Mode mode() const noexcept { return mode_; }

  private:
    Mode mode_;
    double rate_;
    double dt_ = 0;
    int axis_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
