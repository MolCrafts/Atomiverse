/// @file cpu/component/potential.h
/// @brief cpu::Potential — classical force term (pair, bond, coul, kspace, …).
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Classical potential energy / force term.
class Potential : public Component
{
  public:
    /// @brief Kind default: a force term reports under Pair (bonded and reciprocal styles override).
    /// @return `ProfileCategory::pair`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::pair; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }
};

} // namespace ATV::cpu
