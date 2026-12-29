/// @file cpu/component/integrator.h
/// @brief cpu::Integrator — time integration (x, v).
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Advances positions and/or velocities.
class Integrator : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
};

} // namespace ATV::cpu
