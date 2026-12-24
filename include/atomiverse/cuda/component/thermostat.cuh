/// @file cuda/component/thermostat.cuh
/// @brief cuda::Thermostat — temperature control. Kind tag mirroring
///        cpu::Thermostat.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {

/// @brief Modifies velocities to control temperature.
class Thermostat : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cuda
} // namespace ATV
