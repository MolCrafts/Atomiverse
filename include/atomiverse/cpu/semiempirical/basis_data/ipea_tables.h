/// @file cpu/semiempirical/basis_data/ipea_tables.h
/// @brief Static IPEA-xTB (H/B/C/N/O/F/Si/P/S/Cl/Br/I) parameters.
///
/// Ásgeirsson, Bauer, Grimme, Chem. Sci. 2017, DOI 10.1039/c7sc00601b. No
/// runtime parser.
#pragma once

#include <cstddef>

#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace basis_data {

/// @brief Coordination coefficients for main-group s, p and d levels.
inline constexpr double kIpeaCnScale[] = {-0.01, 0.003, 0.005};

/// @brief One IPEA element row. Extra 3s on B/C/N/O/F.
struct IpeaElement {
    int z = 0;              ///< Atomic number.
    int n_shell = 0;        ///< Number of AO shells (2 H, 3 otherwise).
    int ang[3] = {0, 0, 0}; ///< Angular momentum per shell (0=s, 1=p, 2=d).
    int pqn[3] = {0, 0, 0}; ///< Principal quantum number per shell.
    int nprim[3] = {0, 0, 0}; ///< Stewart STO-nG primitive count per shell.
    double level[3] = {0, 0, 0};   ///< Onsite energy h_l [Hartree].
    double zeta[3] = {0, 0, 0};    ///< Slater exponent [1/Bohr].
    double shpoly[3] = {0, 0, 0};  ///< Distance polynomial k_poly (dimensionless).
    double refocc[3] = {0, 0, 0};  ///< Reference shell occupation [e].
    double lgam[3] = {1, 1, 1};    ///< Shell hardness scale (dimensionless).
    bool valence[3] = {true, true, true}; ///< False = extra (n+1)s.
    double gam = 0;     ///< Atomic chemical hardness η [Hartree].
    double gam3 = 0;    ///< Third-order Γ [Hartree].
    double zeff = 0;    ///< Repulsive effective charge (dimensionless).
    double alpha = 0;   ///< Repulsive exponent α [1/Bohr].
    double en = 0;      ///< Pauling electronegativity (dimensionless).
    double rad = 0;     ///< shell-polynomial atomic radius [Å]; converted to Bohr in Π.
    int n_val = 0;      ///< Valence electron count (refocc sum of valence shells).
    int n_ao = 0;       ///< AO count (s=1, p=3, d=5 per shell).
    // CN shift subtracted from each level [Hartree], including the diffuse s shell.
    double kcn[3] = {kIpeaCnScale[ang[0]] * level[0], kIpeaCnScale[ang[1]] * level[1],
                     kIpeaCnScale[ang[2]] * level[2]};
};

/// @brief IPEA parameters in atomic number order.
inline constexpr IpeaElement kIpeaElements[] = {
    // H: 1s (valence) + 2s (polarization).
    {1,
     2,
     {0, 0, 0},
     {1, 2, 0},
     {4, 3, 0},
     {-10.521941 * kXtbEvInHartree, -3.560151 * kXtbEvInHartree, 0},
     {1.306199, 0.398421, 0},
     {0.0, 0.0, 0.0},
     {1.0, 0.0, 0.0},
     {1.0, 1.0, 1.0},
     {true, false, false},
     0.404839,
     1.500000 * 0.1,
     1.292559,
     2.133166,
     2.20,
     0.32,
     1,
     2},
    // B: 2s + 2p + 3s (polarization).
    {5,
     3,
     {0, 1, 0},
     {2, 2, 3},
     {6, 6, 3},
     {-12.479504 * kXtbEvInHartree, -7.044782 * kXtbEvInHartree, -4.032136 * kXtbEvInHartree},
     {1.426737, 1.472693, 1.157688},
     {-0.05397599, 0.14708712, -0.05397599},
     {2, 1, 0},
     {1, 0.7337658, 1},
     {true, true, false},
     0.608113,
     0.0500000,
     5.255954,
     1.066430,
     2.04,
     0.84,
     3,
     5,
     {0, 0, 0}}, // B levels have no coordination shift, including the extra 3s.
    // C: 2s + 2p + 3s (polarization).
    {6,
     3,
     {0, 1, 0},
     {2, 2, 3},
     {6, 6, 3},
     {-15.968100 * kXtbEvInHartree, -9.777107 * kXtbEvInHartree,
      -3.366990 * kXtbEvInHartree},
     {1.979793, 1.850537, 0.633095},
     {-2.692247 * 0.01, 8.177943 * 0.01, -2.692247 * 0.01},
     {2.0, 2.0, 0.0},
     {1.0, 1.0 - 0.0273283, 1.0},
     {true, true, false},
     0.639692,
     1.500000 * 0.1,
     4.427268,
     1.206815,
     2.55,
     0.75,
     4,
     5},
    // N: 2s + 2p + 3s (polarization).
    {7,
     3,
     {0, 1, 0},
     {2, 2, 3},
     {6, 6, 3},
     {-24.040776 * kXtbEvInHartree, -14.426520 * kXtbEvInHartree,
      -5.882278 * kXtbEvInHartree},
     {2.126160, 2.068425, 0.671040},
     {-10.560649 * 0.01, 0.940101 * 0.01, -10.560649 * 0.01},
     {2.0, 3.0, 0.0},
     {1.0, 1.0 + 0.0701245, 1.0},
     {true, true, false},
     0.492599,
     -1.000000 * 0.1,
     5.500005,
     1.622255,
     3.04,
     0.71,
     5,
     5},
    // O: 2s + 2p + 3s (polarization).
    {8,
     3,
     {0, 1, 0},
     {2, 2, 3},
     {6, 6, 3},
     {-26.695120 * kXtbEvInHartree, -16.014457 * kXtbEvInHartree,
      -6.622058 * kXtbEvInHartree},
     {2.575264, 2.159448, 0.958679},
     {-9.907396 * 0.01, 3.920125 * 0.01, -9.907396 * 0.01},
     {2.0, 4.0, 0.0},
     {1.0, 1.0 - 0.2619316, 1.0},
     {true, true, false},
     0.717333,
     -2.000000 * 0.1,
     5.178714,
     2.002624,
     3.44,
     0.64, // distinct from the radius of the D3 CN
     6,
     5},
    // F: 2s + 2p + 3s (polarization).
    {9,
     3,
     {0, 1, 0},
     {2, 2, 3},
     {6, 6, 3},
     {-27.565998 * kXtbEvInHartree, -17.439238 * kXtbEvInHartree, -6.120500 * kXtbEvInHartree},
     {2.304073, 2.314354, 0.570243},
     {-0.11637428, -0.09003663, -0.11637428},
     {2, 5, 0},
     {1, 1.0808738, 1},
     {true, true, false},
     0.574104,
     0.2000000,
     7.370899,
     2.538852,
     3.98,
     0.60,
     7,
     5},
    // Si, P, S and Cl: 3s, 3p and all five 3d functions. The 3d shell is
    // unoccupied in the free atom but uses the valence pair scale.
    {14,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-14.506128 * kXtbEvInHartree, -7.557337 * kXtbEvInHartree, -2.508113 * kXtbEvInHartree},
     {1.521960, 1.609138, 1.168971},
     {-0.14201582, -0.03893343, 0.25499221},
     {2, 2, 0},
     {1, 0.4074166, 1},
     {true, true, true},
     0.438331,
     0.1500000,
     16.898359,
     0.948165,
     1.90,
     1.14,
     4,
     9},
    {15,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-16.954206 * kXtbEvInHartree, -9.866726 * kXtbEvInHartree, -0.997152 * kXtbEvInHartree},
     {2.002025, 1.791833, 1.327886},
     {-0.20056162, -0.07612324, 0.27896649},
     {2, 3, 0},
     {1, 0.6849884, 1},
     {true, true, true},
     0.637801,
     0.1616190,
     16.296596,
     1.047895,
     2.19,
     1.09,
     5,
     9},
    {16,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-24.488821 * kXtbEvInHartree, -12.136640 * kXtbEvInHartree, -1.796070 * kXtbEvInHartree},
     {2.492075, 1.997904, 1.747541},
     {-0.20287694, -0.07124132, 0.17511019},
     {2, 4, 0},
     {1, 0.8043886, 1},
     {true, true, true},
     0.455078,
     0.1020159,
     15.831707,
     1.170894,
     2.58,
     1.04,
     6,
     9},
    {17,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-24.452163 * kXtbEvInHartree, -13.465451 * kXtbEvInHartree, -1.836065 * kXtbEvInHartree},
     {2.559226, 2.054846, 1.762522},
     {-0.09341919, -0.12605796, 0.14905217},
     {2, 5, 0},
     {1, 0.6005102, 1},
     {true, true, true},
     0.559471,
     0.2395510,
     17.000000,
     1.404155,
     3.16,
     1.00,
     7,
     9},
    // Br and I: occupied ns and np shells and an empty nd shell.
    {35,
     3,
     {0, 1, 2},
     {4, 4, 4},
     {6, 6, 4},
     {-19.875752 * kXtbEvInHartree, -12.818655 * kXtbEvInHartree, -3.348113 * kXtbEvInHartree},
     {2.886237, 2.190987, 1.789395},
     {-0.17815502, -0.14058044, 0.05468245},
     {2, 5, 0},
     {1, 0.8559980, 0.90},
     {true, true, true},
     0.732530,
     -0.0500000,
     35.000000,
     1.153580,
     2.96,
     1.17,
     7,
     9},
    {53,
     3,
     {0, 1, 2},
     {5, 5, 5},
     {6, 6, 4},
     {-23.832631 * kXtbEvInHartree, -11.604442 * kXtbEvInHartree, -2.025327 * kXtbEvInHartree},
     {3.117622, 2.248195, 1.831809},
     {-0.21954071, -0.10823970, 0.12522287},
     {2, 5, 0},
     {1, 0.9612013, 0.85},
     {true, true, true},
     0.520472,
     -0.0500000,
     53.000000,
     0.949181,
     2.66,
     1.36,
     7,
     9},
};

/// @brief Global IPEA Hamiltonian / D3 / repulsion numbers.
inline constexpr double kIpeaKs = 2.15;
inline constexpr double kIpeaKp = 2.30;
inline constexpr double kIpeaKd = 2.00;
inline constexpr double kIpeaKsp = 2.25;
inline constexpr double kIpeaKdiff = 2.25;     ///< Polarization-shell k.
inline constexpr double kIpeaKEn = -7.0e-3;    ///< Electronegativity scale.
inline constexpr double kIpeaGExp = 1.0;       ///< Klopman–Ohno exponent.
inline constexpr double kIpeaRepKExp = 1.5;    ///< Repulsion R^kexp.
inline constexpr double kIpeaD3s6 = 1.0;
inline constexpr double kIpeaD3s8 = 2.4;
inline constexpr double kIpeaD3a1 = 0.63;
inline constexpr double kIpeaD3a2 = 5.0;
inline constexpr double kIpeaD3k1 = 16.0;      ///< D3 / exp-CN steepness.
/// Empirical VIP/VEA shift. The published 1.78069 is in units of 0.1 Ha (same
/// scale as GAM3), i.e. **4.8455 eV**. `IP = (E_{N-1}-E_N)[eV] - kIpeaShiftEv`
/// (and EA analogously).
inline constexpr double kIpeaShiftEv = 1.78069 * 0.1 / kXtbEvInHartree;
/// Default electronic temperature for ionized ΔSCC [K].
inline constexpr double kIpeaEtempK = 300.0;

} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
