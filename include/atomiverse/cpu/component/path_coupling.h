/// @file cpu/component/path_coupling.h
/// @brief cpu::PathCoupling — path-band force coupling (NEB spring / climb).
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Path-band force coupling (NEB spring / climbing image, …).
class PathCoupling : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }
};

} // namespace ATV::cpu
