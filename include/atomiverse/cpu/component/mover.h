/// @file cpu/component/mover.h
/// @brief cpu::Mover — MC trial proposal.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

/// @brief Monte Carlo trial proposal (translate, volume, insert/delete, …).
class Mover : public Component
{
  public:
    /// @brief Kind default: time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Identify moves that can insert or delete atoms.
    /// @return True when the output must support a change in atom count.
    [[nodiscard]] virtual bool changes_population() const { return false; }

    /// @brief Does this move cache paths that require a fixed bond graph?
    /// @return True if a selector must exclude connectivity changes.
    [[nodiscard]] virtual bool requires_fixed_connectivity() const { return false; }
    /// True for proposal generators that can change the bond graph.
    [[nodiscard]] virtual bool changes_connectivity() const { return false; }
};

} // namespace ATV::cpu
