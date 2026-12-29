/// @file cpu/semiempirical/internal/gfn2_spin.h
/// @brief On-site collinear spin energy and shell shifts in Hartree.
#pragma once

#include <array>
#include <span>
#include <stdexcept>

#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"

namespace ATV::cpu::semiempirical::internal
{

/// Köhler et al., J. Phys. Chem. A 111, 5622 (2007), and Moradi et al.,
/// arXiv:2405.05761, Eqs. (2)–(3). For one atom, m is the alpha minus
/// beta Mulliken electron population in each valence shell. Return
/// E = mᵀb/2 and write b = scale W m, the alpha potential (beta uses −b).
inline double gfn2_spin(const basis_data::Gfn2ElementRow& atom, double scale, std::span<const double> m,
                        std::span<double> shift)
{
    // Symmetric s,p block packed as ss, sp, pp (indices l + l').
    std::array<double, 3> w;
    switch (atom.z)
    {
    case 1:
        w = {-0.071625, 0., 0.};
        break;
    case 6:
        w = {-0.030500, -0.025025, -0.022675};
        break;
    case 7:
        w = {-0.033075, -0.027500, -0.025450};
        break;
    case 8:
        w = {-0.035075, -0.029538, -0.027850};
        break;
    case 9:
        w = {-0.036900, -0.031187, -0.029925};
        break;
    default:
        throw std::invalid_argument("GFN2: no spin constants for this element");
    }
    const std::size_t count = atom.z == 1 ? 1 : 2;
    if (atom.n_shell != static_cast<int>(count) || m.size() != count || shift.size() != count || atom.l[0] != 0 ||
        (count == 2 && atom.l[1] != 1))
        throw std::invalid_argument("GFN2: expected s on H or s,p on C/N/O/F for spin polarization");

    double energy = 0.;
    for (std::size_t i = 0; i < count; ++i)
    {
        double b = 0.;
        for (std::size_t j = 0; j < count; ++j)
            b += w[i + j] * m[j];
        shift[i] = scale * b;
        energy += m[i] * shift[i];
    }
    return 0.5 * energy;
}

} // namespace ATV::cpu::semiempirical::internal
