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
    /// @brief Identify a measurement that can be run alone in Evaluate.
    /// @return Primary metadata key, empty for observers requiring other terms.
    [[nodiscard]] virtual std::string_view standalone_output() const { return {}; }

    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] Role role() const override { return RoleFlag::FrameImmutable | RoleFlag::Deferred; }
};

} // namespace ATV::cpu
