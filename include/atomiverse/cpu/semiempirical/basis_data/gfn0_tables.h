/// @file cpu/semiempirical/basis_data/gfn0_tables.h
/// @brief Static GFN0-xTB H/C/N/O/F/P/S/Cl rows.
#pragma once

#include "atomiverse/core/dispersion/dftd3_tables.h"
#include <cstddef>

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace basis_data {

/// @brief One GFN0 element (Pracht et al., DOI 10.26434/chemrxiv.8326202.v1).
struct Gfn0Element {
    int z = 0;
    int n_shell = 0;           ///< Two shells for H/C/N/O/F, three for P/S/Cl.
    int pqn[3] = {};       ///< Principal quantum numbers.
    int ang[3] = {};       ///< 0=s, 1=p, 2=d.
    int valence[3] = {};   ///< 1 = valence, 0 = polarisation.
    int nprim[3] = {};     ///< STO-nG primitive count.
    double zeta[3] = {};   ///< Slater exponents.
    double self_e[3] = {}; ///< Atomic levels [eV].
    double k_cn[3] = {};   ///< CN shift [eV], 0.1 times the tabulated value.
    double k_q_shell[3] = {};
    double k_q_atom = 0;
    double shell_poly[3] = {}; ///< s, p, d polynomial strengths.
    double en_ham = 0;             ///< Hamiltonian electronegativity.
    double rad_ang = 0;            ///< Atomic radius [Å] (converted internally).
    double ref_occ[3] = {};
    double rep_alpha = 0;
    double zeff = 0;
    double eeq_chi = 0;
    double eeq_gam = 0;
    double eeq_kcn = 0;
    double eeq_alp = 0;
    double srb_en = 0;
    double srb_r0 = 0;
    double srb_cnfak = 0;
    double rcov_d3_ang = 0; ///< Pyykkö covalent radius [Å] before 4/3.
};

inline constexpr Gfn0Element kGfn0Elements[] = {
    // H
    {1, 2, {1, 2}, {0, 0}, {1, 0}, {3, 2}, {1.2209169, 2.0165983},
     {-11.9223639, -2.8061095}, {0.07116904, 0.07116904}, {0.2591008, 0.2591008},
     0.2473983, {-3.6355142, 0.0}, 1.92, 0.32, {1.0, 0.0}, 2.1885472, 1.2455414,
     1.2500000, -0.3023159, 0.0248762, 0.7490227, 2.30085633, 0.55682207,
     0.17957827, 0.32},
    // C
    {6, 2, {2, 2}, {0, 1}, {1, 1}, {4, 3}, {1.9915841, 1.7845353},
     {-15.7545853, -9.7975356}, {-0.55477603, 0.15631408}, {0.1683176, 0.2988821},
     0.0908886, {-12.8096830, -8.82326510}, 2.48, 0.75, {1.0, 3.0}, 1.2680750,
     4.3101011, 1.3860275, 0.0308461, 0.0643920, 1.8288757, 2.49640820,
     0.98310699, 0.10514203, 0.75},
    // N
    {7, 2, {2, 2}, {0, 1}, {1, 1}, {4, 3}, {2.3225221, 2.0626548},
     {-18.8417536, -11.5390772}, {-0.02818725, 0.06027542},
     {1.6770083, -0.2856884}, -0.0630602, {-12.6808155, -8.80380760}, 2.97, 0.71,
     {1.5, 3.5}, 1.6211038, 4.5460146, 1.5341534, 0.0559522, 0.1053273, 1.9346081,
     2.81007174, 0.98423007, 0.09753494, 0.71},
    // O
    {8, 2, {2, 2}, {0, 1}, {1, 1}, {4, 3}, {2.6718248, 2.2239915},
     {-17.9332316, -11.8400363}, {-0.12537900, -0.02934837},
     {0.5947188, 0.0916715}, -0.0504985, {-16.1325184, -5.51085690}, 3.44, 0.64,
     {2.0, 4.0}, 2.1037547, 4.7850603, 1.5378836, 0.0581228, 0.1394809, 1.6974795,
     4.51078438, 0.76716063, 0.30470380, 0.63},
    // F
    {9, 2, {2, 2}, {0, 1}, {1, 1}, {4, 3}, {2.6161081, 2.4319703},
     {-21.1766889, -12.0966829}, {0.11952872, -0.02001469}, {0.8966240, 0.2645049},
     0.0307638, {-1.9980582, -15.3415612}, 3.50, 0.60, {2, 5}, 2.2062651, 7.3393960,
     1.5890750, 0.1574017, 0.1276675, 0.8169179, 4.67476223, 1.06139799,
     0.23261783, dispersion::tables::kRcovPyykko[9 - 1]},
    // P and S
    {15, 3, {3, 3, 3}, {0, 1, 2}, {1, 1, 1}, {4, 3, 4}, {1.8253512, 1.7857588, 1.6661366},
     {-15.7071105, -9.8725694, -1.6270802}, {0.07048836, -0.02076245, -0.09160855},
     {0.0638088, -0.0488732, 0.1144146}, -0.4636669, {-22.5131801, -15.1342971, 31.3131980},
     2.19, 1.09, {1.5, 3.5, 0}, 1.0684151, 16.7912135, 1.4789559, 0.2124917, 0.1651461, 1.3730859,
     0, 0, 0, dispersion::tables::kRcovPyykko[15 - 1]},
    {16, 3, {3, 3, 3}, {0, 1, 2}, {1, 1, 1}, {4, 3, 4}, {1.8928587, 1.9498486, 1.6934107},
     {-20.1581637, -11.1864809, -0.8356505}, {-0.01240442, -0.00611739, -0.00694984},
     {-0.3628979, -0.1162502, 0.5229391}, 0.0175812, {-27.9640046, -12.6286929, 25.8298106},
     2.58, 1.04, {2, 4, 0}, 1.1882871, 13.3874290, 1.3926377, 0.0580720, 0.0914418, 1.7936326,
     0, 0, 0, dispersion::tables::kRcovPyykko[16 - 1]},
    // Cl
    {17, 3, {3, 3, 3}, {0, 1, 2}, {1, 1, 1}, {4, 3, 4}, {2.4427851, 2.0467885, 2.2975192},
     {-26.2723861, -12.3657994, -1.9017158}, {0.11846012, -0.00422548, -0.10808918},
     {-0.1771804, 0.3541391, 0.1082906}, -0.4977269, {-25.6075631, -14.2698415, 37.2632140},
     3.16, 1.00, {2, 5, 0}, 1.4429448, 13.9700526, 1.4749100, 0.2537467, 0.1213634, 2.4255996,
     0, 0, 0, dispersion::tables::kRcovPyykko[17 - 1]},
};

inline constexpr std::size_t kGfn0NElements =
    sizeof(kGfn0Elements) / sizeof(kGfn0Elements[0]);

// Global GFN0 Hamiltonian / repulsion / SRB scales (gfn0Globals).
inline constexpr double kGfn0Kss = 2.0000000;
inline constexpr double kGfn0Kpp = 2.4868000;
inline constexpr double kGfn0Kdd = 2.27;
inline constexpr double kGfn0Kdiff = 1.1241000;
inline constexpr double kGfn0EnScaleS = 0.6;
inline constexpr double kGfn0EnScaleP = -0.1;
inline constexpr double kGfn0EnScaleD = -0.2;
inline constexpr double kGfn0EnScale4 = 4.0;
inline constexpr double kGfn0RepEnScale = -0.0900000;
inline constexpr double kGfn0SrbShift = 0.0537000;
inline constexpr double kGfn0SrbPrefactor = -0.0129000;
inline constexpr double kGfn0SrbSteepness = 3.4847000;
inline constexpr double kGfn0SrbEnScale = 0.5097000;
inline constexpr double kGfn0D4s8 = 2.8500000;
inline constexpr double kGfn0D4a1 = 0.8000000;
inline constexpr double kGfn0D4a2 = 4.6000000;

} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
