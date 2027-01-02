/// @file src/cpu/semiempirical/dftb2_workspace_mixing.h
/// @brief Choose the charge and spin mixing history depth.
#pragma once

#include "dftb2_workspace_state.h"
#include "dftb_molecular_rows.h"
#include "gfn1_mixing.h"

#include <algorithm>

namespace ATV::cpu::semiempirical
{

inline int DFTB2::Workspace::mixing_depth() const
{
    // Shell populations add residuals. Their square root keeps the Gram work
    // within the quadratic charge shift.
    const int depth = owner->shell_resolved_scc_ ? internal::gfn1_history_depth(charge_offsets.back())
                                                 : internal::dftb2::kSccMixDepth;
    // Independent thermal spin populations introduce additional slowly
    // relaxing modes. Retain more charge/spin residuals for their coupled
    // Anderson solve. The mixer drops linearly dependent history itself.
    return owner->multiplicity_ > 1 && owner->electronic_temperature_ > 0 ? std::max(depth, 24) : depth;
}

} // namespace ATV::cpu::semiempirical
