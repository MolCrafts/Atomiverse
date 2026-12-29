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

/// @brief Whether a +U shell is physically filled.
///
/// The +U energy @f$ \tfrac U2 \sum_i n_i(1-n_i) @f$ penalizes only fillings
/// @f$ n_i @f$ in [0, 1]. A population analysis of overlapping basis functions
/// can leave that range, and the energy then rewards ever larger fillings.
/// @param occupation Symmetric occupation matrix of one shell and spin.
/// @return Whether all fillings are in [-0.5, 1.5].
bool has_physical_fillings(const linalg::RealMatrix& occupation);

/// @brief Whether all +U shells of one spin are physically filled.
/// @param shells Shells with a positive U.
/// @param potential @f$ U(\tfrac12 - n) @f$ in the full basis [Hartree].
bool has_physical_fillings(const PlusUShells& shells, const linalg::RealMatrix& potential);

/// @brief Tell the user that has_physical_fillings failed for the final state.
void warn_unphysical_fillings();

} // namespace ATV::cpu::gpw::internal
