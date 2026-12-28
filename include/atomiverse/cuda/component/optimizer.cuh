/// @file cuda/component/optimizer.cuh
/// @brief cuda::Optimizer — geometry optimization step. Kind tag mirroring
///        cpu::Optimizer; `require_optimizer()` probes this kind.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda
{

/// @brief Proposes a geometry-optimization search direction / step.
class Optimizer : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
};

} // namespace ATV::cuda
