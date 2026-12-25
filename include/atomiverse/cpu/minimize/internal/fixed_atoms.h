#pragma once

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/frame/frame.h"
#include <optional>
#include <stdexcept>

namespace ATV::cpu::minimizer::internal {

using ATV::minimizer::kAtomFixed;

// An absent count leaves the unmasked path free to follow nlocal across migration.
inline std::optional<int> mobile_count(const Frame& f, bool migrating) {
    if (!f.has(kAtomFixed.block, kAtomFixed.key))
        return std::nullopt;
    if (migrating)
        throw std::invalid_argument("atoms.fixed cannot migrate. Use a single "
                                    "rank or omit the column.");
    const auto& column = f.block(kAtomFixed.block).columns().at(kAtomFixed.key);
    if (column.dtype() != ColDType::Int || column.cols() != 1)
        throw std::invalid_argument(
            "Insert atoms.fixed with ColDType::Int and width 1.");
    const auto fixed = f.span(kAtomFixed);
    int mobile = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        if (fixed[i] != 0 && fixed[i] != 1)
            throw std::invalid_argument(
                "Set atoms.fixed to 0 (mobile) or 1 (fixed) on each atom.");
        mobile += fixed[i] == 0;
    }
    return mobile;
}

inline void require_unconstrained_cell(const Frame& f) {
    if (f.has(kAtomFixed.block, kAtomFixed.key))
        throw std::invalid_argument(
            "Cell relaxation cannot preserve atoms.fixed. Use fixed-cell CG, "
            "LBFGS or FIRE.");
}

} // namespace ATV::cpu::minimizer::internal
