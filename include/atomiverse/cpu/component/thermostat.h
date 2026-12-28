/// @file cpu/component/thermostat.h
/// @brief cpu::Thermostat — temperature control.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Temperature control (Nose–Hoover, Langevin, CSVR, …).
class Thermostat : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
};

} // namespace ATV::cpu
