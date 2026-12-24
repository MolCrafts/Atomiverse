/// @file cuda/component/constraint.cuh
/// @brief cuda::Constraint — holonomic constraint projection. Kind tag
///        mirroring cpu::Constraint.
#pragma once

#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {

/// @brief Holonomic constraint projection (SETTLE, RATTLE, ...).
class Constraint : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cuda
} // namespace ATV
