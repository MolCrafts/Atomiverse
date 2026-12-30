/// @file cpu/vibration/hessian_accumulator.h
/// @brief cpu::vib::HessianAccumulator — central-difference Hessian-row build.
///
/// Bound at `vib::Phase::accumulate`, after the user-registered force
/// evaluator has written the `kAtom_fx/fy/fz` columns for displacement
/// `s = ctx.step`.
///
/// Displacement `s` is even for the `+h` evaluation and odd for the `-h`
/// evaluation of Cartesian coordinate `c = s/2`:
///   - even `s`: store the `+h` force vector in `HessianWorkspace::f_plus`.
///   - odd  `s`: pair with the just-evaluated `-h` forces and write the
///     central-difference Hessian row
///     `H[c,:] = (f_minus - f_plus) / span` in run units.
///     Full Cartesian runs use `2h`. Partial Hessians use the separation
///     of the endpoints rounded to the frame's coordinate precision.
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

namespace ATV::cpu::vib
{

/// @brief Structural component that assembles Hessian rows by central
///        differencing the evaluator-produced forces.
///
/// Role is the default (required). `cpu::vib::Hessian` identifies this
/// component by `provides_hessian()` at build-time validation.
class HessianAccumulator : public cpu::Component
{
  public:
    /// @brief Construct bound to a driver-owned workspace.
    /// @param ws Non-owning pointer to the shared Hessian workspace.
    explicit HessianAccumulator(HessianWorkspace* ws) : ws_(ws) {}

    [[nodiscard]] std::string name() const override { return "vib_hessian_accumulator"; }
    [[nodiscard]] bool provides_hessian() const override { return true; }
    /* role default default role 0 */

    /// @brief Default binding: `vib::Phase::accumulate` @ 0.
    /// @return Single binding placing this at the accumulate phase.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::vib::Phase::accumulate, 0)};
    }

    /// @brief Store `+h` forces or write a central-difference Hessian row.
    /// @param ctx Launch context; `ctx.step` is the displacement index `s`.
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (ctx.step >= ws_->final_step())
            return;

        const std::array<const AccReal*, 3> force{ctx.frame.span(kAtom_fx), ctx.frame.span(kAtom_fy),
                                                  ctx.frame.span(kAtom_fz)};
        const int dim = ws_->dimension();
        const auto row = static_cast<int>(ctx.step / 2);
        const bool plus = ctx.step % 2 == 0;
        const double step = ctx.runtime.units.length_from_angstrom(kHessianStepAngstrom);
        double span = 2 * step;
        if (!plus && !ws_->mobile.empty())
        {
            // Match DisplaceStep before periodic wrapping. Far from the origin,
            // rounding can change the separation differently for each mobile row.
            const double origin = ws_->r0[ws_->coordinate(row)];
            const auto upper = static_cast<StorageReal>(origin + step);
            const auto lower = static_cast<StorageReal>(origin - step);
            span = static_cast<double>(upper) - static_cast<double>(lower);
        }

        // For R=R0+Eq, only E^T F contributes. Pair adjacent signs directly into a contiguous row of E^T H E.
        for (int i = 0; i < dim; ++i)
        {
            const int c = ws_->coordinate(i);
            const double value = force[c % 3][c / 3];
            if (!std::isfinite(value))
                throw std::runtime_error("Hessian: nonfinite displaced force");
            if (plus)
            {
                ws_->f_plus[i] = value;
            }
            else
            {
                ws_->hessian(row, i) = (value - ws_->f_plus[i]) / span;
            }
        }
    }

  private:
    HessianWorkspace* ws_; ///< Non-owning; driver-owned.
};

} // namespace ATV::cpu::vib
