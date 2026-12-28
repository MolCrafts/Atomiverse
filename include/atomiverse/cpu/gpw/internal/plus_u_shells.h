/// @file cpu/gpw/internal/plus_u_shells.h
/// @brief The correlated shells of a geometry in the form that
///        `internal/dft_plus_u.h` takes.
#pragma once

#include <vector>

#include "atomiverse/cpu/gpw/gpw_parameters.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Active +U entries and the shell of every basis function.
struct PlusUShells
{
    std::vector<AoShellTag> tags; ///< Atom and angular momentum per basis function.
    std::vector<int> z_of_atom;   ///< Atomic number per atom.
    std::vector<int> z_keys;      ///< Element of each entry of `slots`.
    std::vector<PlusUHa> slots;   ///< Shell and effective U [Hartree].

    /// @brief Whether no shell has a positive U.
    [[nodiscard]] bool empty() const { return slots.empty(); }
};

/// @brief Collect the shells with a positive U.
/// @param atoms Geometry, in the order of its basis functions.
/// @param plus_u Entries of the method; the ones with U ≤ 0 are left out.
/// @return Tags of every basis function, and one slot per active entry.
PlusUShells plus_u_shells(const std::vector<GpwAtom>& atoms, const std::vector<PlusU>& plus_u);

} // namespace ATV::cpu::gpw::internal
