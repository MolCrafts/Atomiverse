#pragma once

#include "atomiverse/cpu/semiempirical/gfn2_method.h"

namespace ATV::cpu::semiempirical
{

inline std::string GFN2::name() const { return "gfn2"; }
inline std::string GFN2::qm_evaluator_name() const { return name(); }
inline void GFN2::prepare(const BuildContext& qm_ctx) { build(qm_ctx); }
inline void GFN2::evaluate(const LaunchContext& qm_ctx) { launch(qm_ctx); }

} // namespace ATV::cpu::semiempirical
