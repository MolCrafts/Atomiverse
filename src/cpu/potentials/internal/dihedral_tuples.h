#pragma once

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace ATV::cpu::internal
{
inline void reserve_dihedrals(const BuildContext& ctx, md::BondedTupleCache& cache, const char* kernel)
{
    const std::size_t width = ctx.frame.meta.get(kDihedralPerAtom);
    const std::size_t capacity = ctx.frame.capacity();
    if (capacity && width > std::numeric_limits<int>::max() / 5 / capacity)
        throw std::length_error(std::string(kernel) + ": too many tuples");
    cache.flat.reserve(5 * capacity * width);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

template <auto Project = dihedral_geom::forces_from_dE_dphi>
inline void tally_dihedral(const LaunchContext& ctx, const dihedral_geom::Geometry& g, double derivative,
                           md::ForceRows tf, md::Voigt6& vir_local, const int* tuple)
{
    const int i1 = tuple[0];
    const int i2 = tuple[1];
    const int i3 = tuple[2];
    const int i4 = tuple[3];
    double f1x = 0;
    double f1y = 0;
    double f1z = 0;
    double f2x = 0;
    double f2y = 0;
    double f2z = 0;
    double f3x = 0;
    double f3y = 0;
    double f3z = 0;
    double f4x = 0;
    double f4y = 0;
    double f4z = 0;
    Project(g, derivative, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);

    if (ctx.forces_requested)
    {
        tf.fx[i1] += f1x;
        tf.fy[i1] += f1y;
        tf.fz[i1] += f1z;
        tf.fx[i2] += f2x;
        tf.fy[i2] += f2y;
        tf.fz[i2] += f2z;
        tf.fx[i3] += f3x;
        tf.fy[i3] += f3y;
        tf.fz[i3] += f3z;
        tf.fx[i4] += f4x;
        tf.fy[i4] += f4y;
        tf.fz[i4] += f4z;
    }

    if (ctx.stress_requested)
    {
        // Virial: (-b1)⊗F1 + b2⊗(F3+F4) + b3⊗F4.
        vir_local.add_pair(-g.b1x, -g.b1y, -g.b1z, f1x, f1y, f1z);
        vir_local.add_pair(g.b2x, g.b2y, g.b2z, f3x + f4x, f3y + f4y, f3z + f4z);
        vir_local.add_pair(g.b3x, g.b3y, g.b3z, f4x, f4y, f4z);
    }
}

} // namespace ATV::cpu::internal
