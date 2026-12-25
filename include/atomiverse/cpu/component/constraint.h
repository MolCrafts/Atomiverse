/// @file cpu/component/constraint.h
/// @brief cpu::Constraint — holonomic constraint projection.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {

/// @brief Holonomic constraint projection (RATTLE, …).
class Constraint : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cpu
} // namespace ATV
