/// @file cpu/semiempirical/internal/nddo_dipole.h
/// @brief Molecular dipole in the NDDO s,p basis.
#pragma once

#include <array>
#include <span>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"

namespace ATV::cpu::semiempirical::internal
{

/// Pople and Beveridge, Approximate Molecular Orbital Theory (1970).
/// With zero differential overlap between atoms and parity on each atom,
/// mu_j = sum_A [q_A R_Aj - 2 <s|r_j|p_j>_A P_A(s,p_j)].
/// Both symmetric entries of the spin-summed density contribute. The
/// packed matrix stores one. One pass over atoms, constant extra space.
/// @return Cartesian dipole [D] about the origin of the unwrapped positions [Å].
inline std::array<double, 3> nddo_dipole(const NDDOSystem& system, std::span<const double> density,
                                         std::span<const double> charges, const StorageReal* x, const StorageReal* y,
                                         const StorageReal* z)
{
    std::array<double, 3> moment{};
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
    {
        moment[0] += charges[a] * x[a];
        moment[1] += charges[a] * y[a];
        moment[2] += charges[a] * z[a];
        const auto& atom = system.atoms[a];
        if (atom.n_orbitals == 1)
            continue;
        const int s = atom.first_ao;
        const double twice_sp = 2 * atom.params->dd * atom.params->bohr_angstrom();
        for (int j = 0; j < 3; ++j)
            moment[j] -= twice_sp * density[packed_index(s + j + 1, s)];
    }
    for (double& component : moment)
        component *= units::kAuDipoleInDebye / units::kBohrInAngstrom;
    return moment;
}

} // namespace ATV::cpu::semiempirical::internal
