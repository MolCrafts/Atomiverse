/// @file cpu/component/mover.h
/// @brief cpu::Mover — MC trial proposal.
#pragma once

#include "atomiverse/cpu/component/component.h"

namespace ATV {
namespace cpu {

/// @brief Monte Carlo trial proposal (translate, volume, insert/delete, …).
class Mover : public Component {
  public:
    /// @brief Kind default: a LAMMPS fix-like step reports under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    /// True for proposal generators that can change the bond graph.
    virtual bool changes_connectivity() const { return false; }
};

} // namespace cpu
} // namespace ATV
