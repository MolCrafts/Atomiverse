/// @file cpu/component/thermostat.h
/// @brief cpu::Thermostat — temperature control.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {

/// @brief Temperature control (Nose–Hoover, Langevin, CSVR, …).
class Thermostat : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cpu
} // namespace ATV
