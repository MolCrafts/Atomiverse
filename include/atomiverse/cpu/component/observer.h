/// @file cpu/component/observer.h
/// @brief cpu::Observer — read-only derived quantities on the Frame.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Derived quantities; does not mutate x / v / f / box / topology.
class Observer : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] Role role() const override { return RoleFlag::FrameImmutable | RoleFlag::Deferred; }
};

} // namespace ATV::cpu
