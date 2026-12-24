/// @file cpu/component/integrator.h
/// @brief cpu::Integrator — time integration (x, v).
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {

/// @brief Advances positions and/or velocities.
class Integrator : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cpu
} // namespace ATV
