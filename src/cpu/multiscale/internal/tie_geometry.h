/// @file cpu/multiscale/internal/tie_geometry.h
/// @brief Local interpolation checks shared by static and moving solids.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/multiscale/continuum_tie.h"

namespace ATV::cpu::internal
{

[[noreturn]] inline void reject_tie(int tie, const std::string& reason)
{
    throw std::invalid_argument("ContinuumTie: tie " + std::to_string(tie) + " " + reason);
}

inline void validate_ties(const Frame& frame)
{
    constexpr double kWeightSlack = 1e-9; // for weights read from text
    if (!frame.blocks.contains("ties") || frame.block("ties").rows() == 0)
        throw std::invalid_argument("ContinuumTie: the block 'ties' is empty or missing; call add_ties");
    const auto node = frame.span(kTieNodes);
    const auto weight = frame.span(kTieWeights);
    const int nodes = frame.block("nodes").rows();
    if (frame.span(kTieAtom).cols() != 1)
        throw std::invalid_argument("ContinuumTie: supply one atom tag per tie");
    if (node.cols() == 0 || node.cols() != weight.cols())
        throw std::invalid_argument("ContinuumTie: 'nodes' and 'weights' need the same positive width");
    for (int t = 0; t < frame.block("ties").rows(); ++t)
    {
        double sum = 0;
        for (int a = 0; a < node.cols(); ++a)
        {
            if (node(t, a) < 0 || node(t, a) >= nodes)
                reject_tie(t, "names node " + std::to_string(node(t, a)) + ", which does not exist");
            sum += weight(t, a);
        }
        if (!(std::abs(sum - 1) <= kWeightSlack))
            reject_tie(t, "has weights that add up to " + std::to_string(sum) + " instead of 1");
    }
}

} // namespace ATV::cpu::internal
