/// @file cpu/scf/internal/dispersion.h
/// @brief D4 forces of the mean-field and post-HF gradients.
/// D3(BJ) composes as scf::D3BJ beside the method and is never folded in here.
#pragma once

#include <optional>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/gradient_result.h"

namespace ATV::cpu::scf::internal
{

/// @brief Add the dispersion leg to a gradient already in the public currency.
///
/// Shared by mean-field and post-HF gradients; their energy already includes
/// E_disp, while D3BJ composes separately as a Potential.
/// @param frame System geometry (Å, Z).
/// @param dispersion D4 parameters; without a value nothing is added.
/// @param gr    Gradient to update in place (forces [eV/Å]); untouched when
///              disabled.
/// @throws std::runtime_error when the evaluator's atom count disagrees with
///         the gradient's.
void add_dispersion_forces(const Frame& frame, const std::optional<D4>& dispersion, GradientResult& gr);

} // namespace ATV::cpu::scf::internal
