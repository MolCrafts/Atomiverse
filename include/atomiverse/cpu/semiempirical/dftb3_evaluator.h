/// @file cpu/semiempirical/dftb3_evaluator.h
/// @brief Component and QM evaluator entry points for DFTB3.
#pragma once

#include "atomiverse/cpu/semiempirical/dftb3_method.h"

namespace ATV::cpu::semiempirical
{

inline std::string DFTB3::name() const { return "dftb3"; }

inline std::string DFTB3::qm_evaluator_name() const { return name(); }

inline void DFTB3::prepare(const BuildContext& qm_ctx) { prepare_(qm_ctx.frame, nullptr); }

inline void DFTB3::evaluate(const LaunchContext& qm_ctx) { launch(qm_ctx); }

} // namespace ATV::cpu::semiempirical
