/// @file src/cpu/semiempirical/dftb2_forces_field.cpp
/// @brief Explicit electric-field energy, forces and stress for DFTB2.
#include "dftb2_forces.h"
#include "dftb2_forces_common.h"

#include <array>
#include <cstddef>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

double add_field(const std::array<double, 3>& field, const std::vector<double>& dq, const StorageReal* x,
                 const StorageReal* y, const StorageReal* z, double volume, bool with_forces,
                 std::array<std::vector<AccReal>, 3>& force, double* stress)
{
    if (field == std::array<double, 3>{})
        return 0.;
    // dq counts excess electrons. The net atomic charge is -dq. The
    // derivative through the overlap is already in the SCC pair gradient.
    double energy = 0.;
    double strain[6]{};
    for (std::size_t a = 0; a < dq.size(); ++a)
    {
        energy += dq[a] * field_shift(field, x[a], y[a], z[a]);
        if (with_forces)
        {
            for (int k = 0; k < 3; ++k)
                force[k][a] -= dq[a] * field[k];
        }
        if (stress)
            add_bond_strain({dq[a] * field[0], dq[a] * field[1], dq[a] * field[2]}, {x[a], y[a], z[a]}, strain);
    }
    if (stress)
    {
        for (int v = 0; v < 6; ++v)
            stress[v] -= strain[v] / volume;
    }
    return energy;
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
