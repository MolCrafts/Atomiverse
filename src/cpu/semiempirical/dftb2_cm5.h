/// @file src/cpu/semiempirical/dftb2_cm5.h
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace ATV::cpu::semiempirical::internal::dftb2
{
// Marenich et al., JCTC 8, 527 (2012), doi:10.1021/ct200866d.
// Apply the CM5 transfer to net Mulliken charges [e] on the continuous
// molecular geometry [Å]. T_ij = -T_ji conserves charge pair by pair.
// All owned pairs contribute, including those outside the orbital cutoff.
inline void cm5_charges(const Frame& frame, std::span<const int> species, std::span<const double> gross,
                        std::span<double> charges)
{
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    std::ranges::copy(gross, charges.begin());
    for (std::size_t i = 0; i < species.size(); ++i)
    {
        const int a = basis_data::stda_index(species[i]);
        for (std::size_t j = i + 1; j < species.size(); ++j)
        {
            if (species[i] == species[j])
                continue;
            const int b = basis_data::stda_index(species[j]);
            const double dx = x[i] - x[j];
            const double dy = y[i] - y[j];
            const double dz = z[i] - z[j];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double contact =
                basis_data::kStdaElements[a].radius_cm5_ang + basis_data::kStdaElements[b].radius_cm5_ang;
            const double transfer = basis_data::kStdaCm5[a][b] * std::exp(-2.474 * (r - contact));
            charges[i] += transfer;
            charges[j] -= transfer;
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
