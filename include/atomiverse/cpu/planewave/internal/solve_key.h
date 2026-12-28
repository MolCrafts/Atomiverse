/// @file cpu/planewave/internal/solve_key.h
/// @brief Identity of one plane-wave SCF solution, shared by both backends.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cstddef>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief Every input that selects one PW SCF solution: atom positions,
///        atomic numbers, provider slots and cell of the Frame, plus each mutable method knob.
///
/// A derivative call whose key equals the previous call's key reuses that
/// call's final state instead of another SCF (`PW::calc_forces` then `PW::calc_stress`).
/// Constructor arguments are immutable and need no entry.
struct SolveKey {
    std::vector<double> values; ///< positions [Å], cell [Å], knobs.
    std::vector<int> integers;  ///< atomic numbers, integer knobs.

    /// @brief Bitwise-equal inputs; a NaN never matches.
    /// @param other Key of another call.
    /// @return True when both calls solve the same problem.
    bool operator==(const SolveKey& other) const = default;
};

/// @brief Key of `method` solving `frame` (electronic units on entry).
/// @param frame Geometry and species of the request.
/// @param method A CPU or CUDA `PW` with the shared public knobs.
/// @return The request's key.
template <class Method>
SolveKey solve_key(const cpu::Frame& frame, const Method& method) {
    SolveKey key;
    const auto n = static_cast<std::size_t>(frame.nlocal());
    key.values.reserve(3 * n + 12);
    const bool slots = frame.has("atoms", kAtomPwSpecies.key);
    key.integers.reserve((slots ? 2 : 1) * n + 12);
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    for (std::size_t i = 0; i < n; ++i) {
        key.values.insert(key.values.end(),
                          {double(x[i]), double(y[i]), double(z[i])});
        key.integers.push_back(int(species[i]));
    }
    if (slots) {
        const auto ids = frame.span(kAtomPwSpecies);
        for (std::size_t i = 0; i < n; ++i)
            key.integers.push_back(ids[i]);
    }
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            key.values.push_back(double(frame.box.cell()(row, column)));
    key.values.insert(key.values.end(),
                      {method.tol, method.mix_beta, method.degauss});
    key.integers.insert(key.integers.end(),
                        {method.fft_grid[0], method.fft_grid[1],
                         method.fft_grid[2], method.max_iter,
                         method.pulay_depth, int(method.spin_polarized),
                         method.multiplicity, int(method.smearing),
                         method.mp_order, method.extra_bands});
    return key;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
