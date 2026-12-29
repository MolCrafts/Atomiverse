/// @file cpu/gpw/basis_data/gapw_tables.h
/// @brief Segmented DZVP-ALL contractions and ALL Gaussian nuclear widths.
/// H (41/1), C and O (621/41/1). Exponents in bohr^-2 multiply normalized
/// primitives. See Krack and Parrinello, PCCP 2, 2105–2112 (2000).
#pragma once

#include <stdexcept>

#include "atomiverse/cpu/gpw/gaussian_basis.h"

namespace ATV::cpu::gpw::basis_data
{
struct AllElectronBasis
{
    GaussianBasis orbitals;
    double radius; ///< Nuclear Gaussian standard deviation in bohr.
};

/// Keep these contractions separate from the pseudopotential basis registry.
inline const AllElectronBasis& dzvp_all(molrs::Element species)
{
    static const AllElectronBasis rows[] = {
        {{molrs::Element::H, "DZVP-ALL",
          {{1, 0, 0, {50.99918, 7.483218, 1.777468, 0.5193295}, {1}, 1,
            {0.009660476, 0.07372886, 0.2958581, 0.7159053}},
           {2, 0, 0, {0.15411}, {1}, 1, {1.0}},
           {2, 1, 1, {0.7}, {1}, 1, {1.0}}}},
         0.20000000},
        {{molrs::Element::C, "DZVP-ALL",
          {{1, 0, 0, {2808.064, 421.1383, 95.58662, 26.739, 8.432827, 2.760582}, {1}, 1,
            {0.00201783, 0.0154332, 0.07558155, 0.2478282, 0.4793725, 0.3338344}},
           {2, 0, 0, {5.447004, 0.4792422}, {1}, 1, {-0.07784077, 0.568956}},
           {3, 0, 0, {0.1461565}, {1}, 1, {1.0}},
           {2, 1, 1, {18.13085, 4.099883, 1.185837, 0.3685974}, {1}, 1,
            {0.01585473, 0.09568277, 0.3049119, 0.4935017}},
           {3, 1, 1, {0.10972}, {1}, 1, {1.0}},
           {3, 2, 2, {0.6}, {1}, 1, {1.0}}}},
         0.34883045},
        {{molrs::Element::O, "DZVP-ALL",
          {{1, 0, 0, {5222.902, 782.5399, 177.2674, 49.51669, 15.66644, 5.17936}, {1}, 1,
            {-0.001936372, -0.01485067, -0.0733187, -0.2451162, -0.4802847, -0.3359427}},
           {2, 0, 0, {10.60144, 0.9423171}, {1}, 1, {0.07880582, -0.5676952}},
           {3, 0, 0, {0.2774746}, {1}, 1, {1.0}},
           {2, 1, 1, {33.42413, 7.622171, 2.238209, 0.68673}, {1}, 1,
            {0.01756033, 0.10763, 0.3235255, 0.4832229}},
           {3, 1, 1, {0.1938135}, {1}, 1, {1.0}},
           {3, 2, 2, {0.8}, {1}, 1, {1.0}}}},
         0.24762086},
    };
    for (const auto& row : rows)
        if (row.orbitals.element == species)
            return row;
    throw std::invalid_argument("DZVP-ALL requires H, C or O");
}
} // namespace ATV::cpu::gpw::basis_data
