/// @file src/cpu/semiempirical/dftb2_cm5.h
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace ATV::cpu::semiempirical::internal::dftb2
{
// The mio third-period pairs use the elemental Dz differences, while
// H/C/N/O use the six fitted pair parameters shared with sTDA.
struct Cm5Element
{
    int fitted_index;
    double radius_ang;
    double dz;
};

inline Cm5Element cm5_element(int z)
{
    if (z == 15)
        return {-1, 1.09, -.0756};
    if (z == 16)
        return {-1, 1.04, -.0565};
    constexpr double dz[] = {.0056, -.0446, -.1072, -.0802};
    const int i = basis_data::stda_index(z);
    return {i, basis_data::kStdaElements[i].radius_cm5_ang, dz[i]};
}

// Marenich et al., JCTC 8, 527 (2012), doi:10.1021/ct200866d.
// Apply the CM5 transfer to net Mulliken charges [e] on the continuous
// molecular geometry [Å]. T_ij = -T_ji conserves charge pair by pair.
// All owned pairs contribute, including those outside the orbital cutoff.
inline void cm5_charges(const Frame& frame, std::span<const int> species, std::span<const double> gross,
                        std::span<double> charges, const PairList& molecule)
{
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    std::ranges::copy(gross, charges.begin());
    for (int i = 0; i < molecule.inum; ++i)
    {
        const auto a = cm5_element(species[i]);
        for (int k = 0; k < molecule.numneigh[i]; ++k)
        {
            const int j = molecule.neighbors[molecule.firstneigh[i] + k];
            if (j <= i || species[i] == species[j])
                continue;
            const auto b = cm5_element(species[j]);
            const double dx = x[i] - x[j];
            const double dy = y[i] - y[j];
            const double dz = z[i] - z[j];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double contact = a.radius_ang + b.radius_ang;
            const double parameter = a.fitted_index >= 0 && b.fitted_index >= 0
                                         ? basis_data::kStdaCm5[a.fitted_index][b.fitted_index]
                                         : a.dz - b.dz;
            const double transfer = parameter * std::exp(-2.474 * (r - contact));
            charges[i] += transfer;
            charges[j] -= transfer;
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
