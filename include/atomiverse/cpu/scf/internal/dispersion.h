/// @file cpu/scf/internal/dispersion.h
/// @brief Legacy D4 energy/gradient bookkeeping for mean-field and post-HF.
/// D3(BJ) composes as scf::D3BJ beside the method and is never folded in here.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/gradient_result.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

/// @brief Add the dispersion leg to a gradient already in the public currency.
///
/// Shared by mean-field and post-HF gradients; their energy already includes
/// E_disp, while D3BJ composes separately as a Potential.
/// @param frame System geometry (Å, Z).
/// @param d4    PBE-D4 requested.
/// @param gr    Gradient to update in place (forces [eV/Å]); untouched when
///              disabled.
/// @throws std::runtime_error when the evaluator's atom count disagrees with
///         the gradient's.
void add_dispersion_forces(const Frame& frame, bool d4, GradientResult& gr);

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
