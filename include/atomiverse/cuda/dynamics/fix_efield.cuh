/// @file cuda/dynamics/fix_efield.cuh
/// @brief CUDA uniform external electric field, constant in time. CUDA-free
///        header.
#pragma once
#include "atomiverse/core/unit_system.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV
{
namespace cuda
{
namespace md
{

/// @brief CUDA sibling of `cpu::md::FixEfield`: a uniform field on charges.
///
///   \[
///     \mathbf{F}_i \mathrel{+}= q_i \mathbf{E}\,\texttt{qe2f},\qquad
///     U \mathrel{+}= -\sum_i q_i\,\texttt{qe2f}\,\mathbf{E}\cdot
///     \mathbf{r}_i^{\mathrm{u}},
///     \qquad \mathbf r^{\mathrm u} = \mathbf r + H\,\mathbf n
///   \]
///
/// Field, charge, force and energy follow the run unit profile; `qe2f` is its
/// `electric_field` conversion, prepared in `build()`. \(H\) is the current
/// device cell (lattice vectors in
/// columns, any shape) and \(\mathbf n\) the device image flags, which the
/// CUDA integrators advance on every wrap. Same energy convention as the CPU
/// class (its energy enters the potential energy): unbounded under PBC,
/// drifting by the work the field does on migrating ions. **No virial** (off by
/// default), so `SystemScalars::stress` excludes the field.
///
/// Device-only and graph-capturable: one thread per owned atom, a fixed-point
/// owned force add, and an FP64 block reduction of the energy on steps that
/// request it. Nothing is read back. The field components are baked into the
/// captured launch; `graph_epoch()` changes when they do.
///
/// Registered through `set_evaluator` (force phase) or, with
/// `default_bindings()`, at `post_force @ +100` like the CPU class.
class FixEfield : public cuda::Potential, public cuda::ExternalDrive
{
  public:
    /// @param Ex Field x-component [run electric field].
    /// @param Ey Field y-component [run electric field].
    /// @param Ez Field z-component [run electric field].
    FixEfield(double Ex, double Ey, double Ez) { set_field(Ex, Ey, Ez); }

    /// @brief Replace the field.
    /// @param Ex Component along x [run electric field].
    /// @param Ey Component along y [run electric field].
    /// @param Ez Component along z [run electric field].
    void set_field(double Ex, double Ey, double Ez)
    {
        if (!std::isfinite(Ex) || !std::isfinite(Ey) || !std::isfinite(Ez))
            throw std::invalid_argument("FixEfield: field Ex, Ey, Ez must be finite [run electric field]");
        Ex_ = Ex;
        Ey_ = Ey;
        Ez_ = Ez;
    }
    /// @return Field component along x [run electric field].
    [[nodiscard]] double Ex() const noexcept { return Ex_; }
    /// @return Field component along y [run electric field].
    [[nodiscard]] double Ey() const noexcept { return Ey_; }
    /// @return Field component along z [run electric field].
    [[nodiscard]] double Ez() const noexcept { return Ez_; }

    std::string name() const override { return "fix_efield"; }
    /// @brief Under rRESPA the field force is added on the outermost rRESPA
    ///        level only.
    bool supports_respa() const override { return true; }
    bool graph_capturable() const override { return true; }
    /// @brief Track edits to the captured arguments and cached initial force.
    /// @return Stable generation until the next observed edit.
    std::uint64_t graph_epoch() const override;

    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    void launch(const LaunchContext& ctx) override;
    void build(const BuildContext& ctx) override { field_units_ = ctx.runtime.units.electric_field; }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    const cuda::ExternalDrive* as_external_drive() const override { return this; }
    /// @brief Enqueue f −= q E qe2f on rows [0, n): the field is applied work,
    ///        not part of the interaction energy.
    void subtract_drive_force(const LaunchContext& ctx, int n, double* fx, double* fy, double* fz) const override;
    std::uint64_t drive_epoch() const override { return graph_epoch(); }

  private:
    double Ex_ = 0.0, Ey_ = 0.0, Ez_ = 0.0;
    mutable ATV::internal::ForceArgumentRevision revision_;
    units::Conversion field_units_;
};

} // namespace md
} // namespace cuda
} // namespace ATV
