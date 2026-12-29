/// @file cuda/component/thermostat.cuh
/// @brief cuda::Thermostat — temperature control. Kind tag mirroring
///        cpu::Thermostat.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda
{

/// @brief Modifies velocities to control temperature.
class Thermostat : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
};

} // namespace ATV::cuda
