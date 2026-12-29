/// @file cpu/component/bias.h
/// @brief cpu::Bias — collective-variable / external bias on energy and forces.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{
namespace md
{
class MD;
}

/// @brief Collective-variable or external bias (energy + forces).
class Bias : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }

  private:
    friend class Runtime;
    friend class md::MD;
    // Only MD budgets production launches before each run.
    [[nodiscard]] virtual bool requires_md_history() const { return false; }
    // Reserve history before each chunk, including continued runs.
    virtual void reserve_history(BigInt /*unused*/) {}
};

} // namespace ATV::cpu
