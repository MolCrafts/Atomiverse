/// @file cuda/component/constraint.cuh
/// @brief cuda::Constraint — holonomic constraint projection. Kind tag
///        mirroring cpu::Constraint.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda
{

/// @brief Holonomic constraint projection (SETTLE, RATTLE, ...).
class Constraint : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
};

} // namespace ATV::cuda
