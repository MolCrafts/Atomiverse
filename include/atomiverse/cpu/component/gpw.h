/// @file cpu/component/gpw.h
/// @brief cpu::GPW — Gaussian-and-plane-waves DFT energy.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Gaussian-and-plane-waves DFT electronic structure.
class GPW : public Component
{
  public:
    /// @brief Kind default: an electronic method reports under Electronic.
    /// @return `ProfileCategory::electronic`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::electronic; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }
};

} // namespace ATV::cpu
