/// @file src/cpu/semiempirical/xtb_qm_rows.h
/// @brief Full list for a private QM frame, independent of any parent halo.
#pragma once

#include "dftb_molecular_rows.h"
#include <memory>

namespace ATV::cpu::semiempirical::internal
{
// The QM frame contains just the selected atoms and link caps. Its complete
// owner topology stays valid as they move. Renew the private provider if
// the unwrapped geometry outgrows its reach.
class XtbQmRows
{
  public:
    XtbQmRows(const Frame& frame, std::optional<double> reach) { refresh(frame, reach); }

    [[nodiscard]] Context& runtime() const { return rows_->context()->runtime; }

    void evaluate(Component& method, const LaunchContext& ctx, std::optional<double> reach)
    {
        refresh(ctx.frame, reach);
        method.launch({runtime(), ctx.frame, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
    }

  private:
    void refresh(const Frame& frame, std::optional<double> reach)
    {
        if (!reach)
            throw std::logic_error("xTB: no cutoff for private QM frame");
        if (!rows_ || *reach > rows_->list()->cutoff)
            rows_ = std::make_shared<MolecularRows>(true, frame, nullptr, *reach);
    }

    std::shared_ptr<const MolecularRows> rows_;
};
} // namespace ATV::cpu::semiempirical::internal
