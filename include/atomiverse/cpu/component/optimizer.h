/// @file cpu/component/optimizer.h
/// @brief cpu::Optimizer — geometry optimizer step (L-BFGS, CG, …).
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {

/// @brief One geometry-optimizer iteration step.
class Optimizer : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
};

} // namespace cpu
} // namespace ATV
