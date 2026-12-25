/// @file core/oscillating_efield.h
/// @brief Schedule checks and Verlet sampling for a uniform cosine field.
#pragma once

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/stage.h"

namespace ATV::md::internal {

inline void validate_oscillating_field(const auto& field) {
    if (!std::isfinite(field.period) || field.period <= 0
        || !std::isfinite(field.dt) || field.dt <= 0)
        throw std::invalid_argument(
            "FixOscillatingEfield: period and dt must be finite and positive");
    if (!std::isfinite(field.Ex0) || !std::isfinite(field.Ey0)
        || !std::isfinite(field.Ez0) || !std::isfinite(field.phase))
        throw std::invalid_argument(
            "FixOscillatingEfield: amplitudes and phase must be finite");
}

// Verlet increments the counter after dispatch. Except during setup,
// force and post_force already see the coordinates after drift.
inline bool field_after_drift(int stage, bool initializing) {
    return !initializing
           && (stage == slot_of(Phase::force)
               || stage == slot_of(Phase::post_force));
}

} // namespace ATV::md::internal
