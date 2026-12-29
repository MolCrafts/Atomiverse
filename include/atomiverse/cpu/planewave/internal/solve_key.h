/// @file cpu/planewave/internal/solve_key.h
/// @brief Identity of one plane-wave SCF solution, shared by both backends.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw_parameters.h"

#include <array>
#include <cstddef>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief Every input that selects one PW SCF solution: atom positions,
///        atomic numbers, provider slots and cell of the Frame, plus each value of a `set_*`.
///
/// A derivative call whose key equals the previous call's key reuses that
/// call's final state instead of another SCF (`PW::calc_forces` then `PW::calc_stress`).
/// Constructor arguments are immutable and need no entry.
struct SolveKey
{
    std::vector<double> values; ///< positions [Å], cell [Å], knobs.
    std::vector<int> integers;  ///< atomic numbers, integer knobs.

    /// @brief Bitwise-equal inputs; a NaN never matches.
    /// @param other Key of another call.
    /// @return True when both calls solve the same problem.
    bool operator==(const SolveKey& other) const = default;
};

/// @brief Key of `method` solving `frame` (electronic units on entry).
/// @param frame Geometry and species of the request.
/// @param method Parameters of a CPU or CUDA `PW`.
/// @return The request's key.
inline SolveKey solve_key(const cpu::Frame& frame, const PWParameters& method)
{
    SolveKey key;
    const auto n = static_cast<std::size_t>(frame.nlocal());
    key.values.reserve(3 * n + 12);
    const bool slots = frame.has("atoms", kAtomPwSpecies.key);
    key.integers.reserve((slots ? 2 : 1) * n + 12);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    for (std::size_t i = 0; i < n; ++i)
    {
        key.values.insert(key.values.end(), {x[i], y[i], z[i]});
        key.integers.push_back(species[i]);
    }
    if (slots)
    {
        const auto ids = frame.span(kAtomPwSpecies);
        for (std::size_t i = 0; i < n; ++i)
            key.integers.push_back(ids[i]);
    }
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
            key.values.push_back(static_cast<double>(frame.box.cell()(row, column)));
    }
    key.values.insert(key.values.end(), {method.tol(), method.mix_beta(), method.degauss()});
    const auto grid = method.fft_grid().value_or(std::array<int, 3>{});
    key.integers.insert(key.integers.end(),
                        {grid[0], grid[1], grid[2], method.max_iter(), method.pulay_depth(),
                         static_cast<int>(method.spin_polarized()), method.multiplicity().value_or(0),
                         static_cast<int>(method.smearing()), method.mp_order(), method.extra_bands()});
    const auto& k = method.k_points();
    key.integers.insert(key.integers.end(), {k.mesh[0], k.mesh[1], k.mesh[2], static_cast<int>(k.gamma_centered),
                                             static_cast<int>(k.time_reversal)});
    return key;
}

} // namespace ATV::cpu::pw::internal
