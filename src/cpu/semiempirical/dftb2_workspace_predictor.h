/// @file src/cpu/semiempirical/dftb2_workspace_predictor.h
/// @brief Size the charge and spin predictor without losing history.
#pragma once

#include "dftb2_workspace_state.h"

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_predictor()
{
    if (weights.empty())
        return;
    const auto n = spin_species.size();
    predictor_species.reserve(n);
    const auto size = charge_count() + (shells ? shell_in.size() : n);
    prediction.resize(size);
    accepted.resize(size);
    // A failed solve on a smaller system must not truncate valid history.
    if (history.size() < size * weights.size())
        history.resize(size * weights.size());
}

} // namespace ATV::cpu::semiempirical
