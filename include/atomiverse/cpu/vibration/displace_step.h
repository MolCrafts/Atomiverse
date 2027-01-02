/// @file cpu/vibration/displace_step.h
/// @brief cpu::vib::DisplaceStep — applies the +/-h Cartesian displacement.
///
/// Bound at `vib::Phase::displace`. For displacement index `s = ctx.step`
/// (`0 <= s < 2D`) it decodes the Cartesian coordinate and sign and sets
/// the frame coordinates to `R0 +/- h*e_{i.alpha}`:
///
/// @code
///   coordinate c = coordinate(s / 2)        (0 <= c < 3N)   atom i = c/3, axis = c%3
///   sign       = (s % 2 == 0) ? +1 : -1
/// @endcode
///
/// On the final finalize pass (`s == 2D`) it restores the frame to the
/// cached equilibrium geometry `R0`.
///
/// Convert the fixed 0.001 Angstrom displacement to the run's length unit.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

namespace ATV::cpu::vib
{

/// @brief Structural component that displaces one Cartesian coordinate.
///
/// `role() == None`; it mutates positions only.
class DisplaceStep : public cpu::Component
{
  public:
    /// @brief Construct bound to a driver-owned workspace.
    /// @param ws Non-owning pointer to the shared Hessian workspace.
    explicit DisplaceStep(HessianWorkspace* ws) : ws_(ws) {}

    [[nodiscard]] std::string name() const override { return "vib_displace_step"; }
    /* role default default role 0 */

    /// @brief Default binding: `vib::Phase::displace` @ 0.
    /// @return Single binding placing this at the displace phase.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::vib::Phase::displace, 0)};
    }

    /// @brief Set frame coordinates to `R0 +/- h*e_{i.alpha}` (or restore `R0`).
    /// @param ctx Launch context; `ctx.step` is the displacement index `s`.
    void launch(const cpu::LaunchContext& ctx) override
    {
        const int n = ws_->n_atoms;

        // Hoisted once at the top of launch() -- dominates both the restore
        // loop below and the single-coordinate shift.
        StorageReal* __restrict sp_x = ctx.frame.span(kAtom_x);
        StorageReal* __restrict sp_y = ctx.frame.span(kAtom_y);
        StorageReal* __restrict sp_z = ctx.frame.span(kAtom_z);

        // Restore every coordinate to R0 first — this both clears the
        // previous displacement and handles the final (s == 2D) restore pass.
        for (int i = 0; i < n; ++i)
        {
            sp_x[i] = ws_->r0[3 * i + 0];
            sp_y[i] = ws_->r0[3 * i + 1];
            sp_z[i] = ws_->r0[3 * i + 2];
        }

        // A neighbor rebuild can wrap a displacement across a face. Its
        // image belongs to that displacement alone, even with zero skin.
        if (ctx.frame.has("atoms", "image") && !ctx.frame.block("atoms").unset("image"))
            std::ranges::copy(ws_->image0, ctx.frame.span(kAtom_image).data());

        if (ctx.step >= ws_->final_step())
            return; // finalize pass: leave the frame at R0.

        const auto coord = ws_->coordinate(static_cast<int>(ctx.step / 2));
        const double sign = (ctx.step % 2 == 0) ? +1.0 : -1.0;
        const int atom = coord / 3;
        const int axis = coord % 3;
        const double shift = sign * ctx.runtime.units.length_from_angstrom(kHessianStepAngstrom);

        if (axis == 0)
        {
            sp_x[atom] += shift;
        }
        else if (axis == 1)
        {
            sp_y[atom] += shift;
        }
        else
        {
            sp_z[atom] += shift;
        }
    }

  private:
    HessianWorkspace* ws_; ///< Non-owning; driver-owned.
};

} // namespace ATV::cpu::vib
