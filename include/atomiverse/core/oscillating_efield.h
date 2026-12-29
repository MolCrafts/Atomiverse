/// @file core/oscillating_efield.h
/// @brief Schedule checks and Verlet sampling for a uniform cosine field.
#pragma once

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/stage.h"

namespace ATV::md::internal
{

inline void validate_oscillating_amplitude(double Ex0, double Ey0, double Ez0)
{
    if (!std::isfinite(Ex0) || !std::isfinite(Ey0) || !std::isfinite(Ez0))
        throw std::invalid_argument("FixOscillatingEfield: amplitudes Ex0, Ey0, Ez0 must be finite");
}

inline void validate_oscillating_waveform(double period, double phase)
{
    if (!(period > 0.0) || !std::isfinite(period))
        throw std::invalid_argument("FixOscillatingEfield: period must be finite and > 0");
    if (!std::isfinite(phase))
        throw std::invalid_argument("FixOscillatingEfield: phase must be finite [rad]");
}

inline void validate_oscillating_timestep(double timestep)
{
    if (!(timestep > 0.0) || !std::isfinite(timestep))
        throw std::invalid_argument("FixOscillatingEfield: timestep must be finite and > 0");
}

// Verlet increments the counter after dispatch. Except during setup,
// force and post_force already see the coordinates after drift.
inline bool field_after_drift(int stage, bool initializing)
{
    return !initializing && (stage == slot_of(Phase::force) || stage == slot_of(Phase::post_force));
}

} // namespace ATV::md::internal
