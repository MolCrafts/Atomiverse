/// @file cuda/dynamics/barostat.cuh
/// @brief Barostat -- Berendsen-style isotropic pressure coupling.
///
/// Rescales box and positions: μ = (1 - β*dt/τ_p * (P_target - P))^(1/3).
/// Reads stress tensor from DeviceFrame::stress (requires Virial to run first).
/// CUDA-free header.
#pragma once

#include "atomiverse/cuda/component/barostat.cuh"

#include <memory>
#include <string>

#include "atomiverse/core/role.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief Berendsen isotropic barostat.
///
/// Binds to final_integrate at order +200 (after VelocityVerlet + NoseHoover).
/// Requires Virial at post_force to populate DeviceFrame::stress.
class Barostat : public cuda::Barostat
{
  public:
    /// @brief Construct barostat.
    /// @param P_target Target pressure [style pressure].
    /// @param tau_p    Pressure coupling time [style time].
    /// @param dt       Time step [style time].
    /// @param bulk_modulus Bulk modulus [style pressure], default 10.
    Barostat(double P_target, double tau_p, double dt, double bulk_modulus = 10.0);
    ~Barostat() override;
    Barostat(const Barostat&) = delete;
    Barostat& operator=(const Barostat&) = delete;
    Barostat(Barostat&&) noexcept;
    Barostat& operator=(Barostat&&) noexcept;

    [[nodiscard]] bool changes_box(int /*unused*/) const override { return true; }
    [[nodiscard]] std::string name() const override { return "barostat"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }

    /// @brief Structural role — the pressure controller.
    ///
    /// Mirrors `cpu::md::Barostat`.
    /// @return ComponentRole::Barostat.
    /* role via Barostat base */
    /// @brief Reads — consumes `Stress` to drive the Berendsen volume
    ///        rescale, so it demands the virial every step (`demand()`).

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    double P_target_, tau_p_, dt_, bulk_modulus_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
