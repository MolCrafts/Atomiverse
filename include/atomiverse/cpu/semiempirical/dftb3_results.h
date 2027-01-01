/// @file cpu/semiempirical/dftb3_results.h
/// @brief SCC energy terms and residual from the last DFTB3 evaluation.
#pragma once

#include "atomiverse/cpu/semiempirical/dftb3_method.h"

namespace ATV::cpu::semiempirical
{

inline double DFTB3::last_e2() const { return in_frame_units_(e2_); }

inline double DFTB3::last_e3() const { return in_frame_units_(e3_); }

inline double DFTB3::last_scc_residual() const { return scc_residual_; }

} // namespace ATV::cpu::semiempirical
