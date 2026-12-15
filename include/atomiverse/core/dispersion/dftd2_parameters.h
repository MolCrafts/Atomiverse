/// @file core/dispersion/dftd2_parameters.h
/// @brief Grimme DFT-D2 atomic parameters (C6 and van der Waals radius R0).
///
/// Source: S. Grimme, J. Comput. Chem. 27, 1787 (2006), as carried
/// by Quantum ESPRESSO 7.6 `Modules/mm_dispersion.f90` (`init_london`,
/// `vdw_coeffs`; GitHub QEF/q-e tag `qe-7.6`, file SHA-256
/// 986dbf27cbbc57207c988e5fd5668f5823c227dd72bacd364d85420043464630). QE took
/// the records from the DFT-D2 section of Grimme's `dftd3.f` and converted
/// them with 1 J nm⁶ mol⁻¹ = 34.69 Ry Bohr⁶ and Å → Bohr, rounded to three
/// decimals; QE's own Z = 55–86 rows are by M. Andersson (2011). The values
/// below are QE's converted numbers verbatim, so a QE run is the oracle.
/// In-tree static data: nothing is parsed at build, test or run time.
/// Physics lives with the consumer (plane-wave `core/planewave/internal/d2.h`).
#pragma once

#include <array>
#include <stdexcept>
#include <string>

namespace ATV::dispersion {

/// @brief Largest atomic number with tabulated D2 parameters (Rn).
inline constexpr int kD2MaxElement = 86;

/// @brief D2 parameters of one element, in QE's units.
struct D2Element {
    double c6_ry_bohr6; ///< Atomic C6 [Ry Bohr⁶] (C6_ij = √(C6_i C6_j)).
    double
        radius_bohr; ///< van der Waals radius R0 [Bohr] (R_ij = R0_i + R0_j).
};

/// @brief Grimme 2006 D2 table for Z = 1..86, index Z − 1 (QE `vdw_coeffs`).
inline constexpr std::array<D2Element, kD2MaxElement> kD2Elements{{
    {4.857, 1.892},     //  1 H
    {2.775, 1.912},     //  2 He
    {55.853, 1.559},    //  3 Li
    {55.853, 2.661},    //  4 Be
    {108.584, 2.806},   //  5 B
    {60.710, 2.744},    //  6 C
    {42.670, 2.640},    //  7 N
    {24.284, 2.536},    //  8 O
    {26.018, 2.432},    //  9 F
    {21.855, 2.349},    // 10 Ne
    {198.087, 2.162},   // 11 Na
    {198.087, 2.578},   // 12 Mg
    {374.319, 3.097},   // 13 Al
    {320.200, 3.243},   // 14 Si
    {271.980, 3.222},   // 15 P
    {193.230, 3.180},   // 16 S
    {175.885, 3.097},   // 17 Cl
    {159.927, 3.014},   // 18 Ar
    {374.666, 2.806},   // 19 K
    {374.666, 2.785},   // 20 Ca
    {374.666, 2.952},   // 21 Sc
    {374.666, 2.952},   // 22 Ti
    {374.666, 2.952},   // 23 V
    {374.666, 2.952},   // 24 Cr
    {374.666, 2.952},   // 25 Mn
    {374.666, 2.952},   // 26 Fe
    {374.666, 2.952},   // 27 Co
    {374.666, 2.952},   // 28 Ni
    {374.666, 2.952},   // 29 Cu
    {374.666, 2.952},   // 30 Zn
    {589.405, 3.118},   // 31 Ga
    {593.221, 3.264},   // 32 Ge
    {567.896, 3.326},   // 33 As
    {438.498, 3.347},   // 34 Se
    {432.600, 3.305},   // 35 Br
    {416.642, 3.264},   // 36 Kr
    {855.833, 3.076},   // 37 Rb
    {855.833, 3.035},   // 38 Sr
    {855.833, 3.097},   // 39 Y
    {855.833, 3.097},   // 40 Zr
    {855.833, 3.097},   // 41 Nb
    {855.833, 3.097},   // 42 Mo
    {855.833, 3.097},   // 43 Tc
    {855.833, 3.097},   // 44 Ru
    {855.833, 3.097},   // 45 Rh
    {855.833, 3.097},   // 46 Pd
    {855.833, 3.097},   // 47 Ag
    {855.833, 3.097},   // 48 Cd
    {1294.678, 3.160},  // 49 In
    {1342.899, 3.409},  // 50 Sn
    {1333.532, 3.555},  // 51 Sb
    {1101.101, 3.575},  // 52 Te
    {1092.775, 3.575},  // 53 I
    {1040.391, 3.555},  // 54 Xe
    {10937.246, 3.405}, // 55 Cs
    {7874.678, 3.330},  // 56 Ba
    {6114.381, 3.251},  // 57 La
    {4880.348, 3.313},  // 58 Ce
    {4880.348, 3.313},  // 59 Pr
    {4880.348, 3.313},  // 60 Nd
    {4880.348, 3.313},  // 61 Pm
    {4880.348, 3.313},  // 62 Sm
    {4880.348, 3.313},  // 63 Eu
    {4880.348, 3.313},  // 64 Gd
    {4880.348, 3.313},  // 65 Tb
    {4880.348, 3.313},  // 66 Dy
    {4880.348, 3.313},  // 67 Ho
    {4880.348, 3.313},  // 68 Er
    {4880.348, 3.313},  // 69 Tm
    {4880.348, 3.313},  // 70 Yb
    {4880.348, 3.313},  // 71 Lu
    {3646.454, 3.378},  // 72 Hf
    {2818.308, 3.349},  // 73 Ta
    {2818.308, 3.349},  // 74 W
    {2818.308, 3.349},  // 75 Re
    {2818.308, 3.349},  // 76 Os
    {2818.308, 3.349},  // 77 Ir
    {2818.308, 3.349},  // 78 Pt
    {2818.308, 3.349},  // 79 Au
    {1990.022, 3.322},  // 80 Hg
    {1986.206, 3.752},  // 81 Tl
    {2191.161, 3.673},  // 82 Pb
    {2204.274, 3.586},  // 83 Bi
    {1917.830, 3.789},  // 84 Po
    {1983.327, 3.762},  // 85 At
    {1964.906, 3.636},  // 86 Rn
}};

/// @brief Tabulated D2 parameters of one element.
/// @param atomic_number Atomic number Z.
/// @return C6 [Ry Bohr⁶] and R0 [Bohr] of Z.
/// @throws std::invalid_argument for Z outside 1..86 (no fallback value).
inline D2Element d2_element(int atomic_number) {
    if (atomic_number < 1 || atomic_number > kD2MaxElement)
        throw std::invalid_argument(
            "D2: no Grimme 2006 parameters for atomic number "
            + std::to_string(atomic_number)
            + " (core/dispersion/dftd2_parameters.h covers Z = 1..86)");
    return kD2Elements[atomic_number - 1];
}

} // namespace ATV::dispersion
