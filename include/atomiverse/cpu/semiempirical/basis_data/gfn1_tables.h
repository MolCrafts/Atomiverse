/// @file cpu/semiempirical/basis_data/gfn1_tables.h
/// @brief Static GFN1-xTB molecular parameters.
///
/// Grimme, Bannwarth, Shushkov, JCTC 2017, DOI 10.1021/acs.jctc.7b00118. No
/// runtime parser.
#pragma once

#include <cstddef>

#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace basis_data {

/// @brief One GFN1 element row.
struct Gfn1Element {
    int z = 0;            ///< Atomic number.
    int n_shell = 0;      ///< Number of AO shells.
    int ang[3] = {};  ///< Angular momentum per shell (0=s, 1=p, 2=d).
    int pqn[3] = {};  ///< Principal quantum number per shell.
    int nprim[3] = {};///< Stewart STO-nG primitive count per shell.
    double level[3] = {};   ///< Onsite energy h_l [Hartree].
    double zeta[3] = {};    ///< Slater exponent [1/Bohr].
    double shpoly[3] = {};  ///< Distance polynomial k_poly (dimensionless).
    double refocc[3] = {};  ///< Reference shell occupation [e].
    double lgam[3] = {1, 1, 1};    ///< Shell hardness scale (dimensionless).
    bool valence[3] = {true, true, true}; ///< False = polarization (H 2s).
    double gam = 0;     ///< Atomic chemical hardness η [Hartree].
    double gam3 = 0;    ///< Third-order Γ [Hartree].
    double zeff = 0;    ///< Repulsive effective charge (dimensionless).
    double alpha = 0;   ///< Repulsive exponent α [1/Bohr].
    double en = 0;      ///< Pauling electronegativity (dimensionless).
    double rad = 0;     ///< Hamiltonian radius [Å]; converted to Bohr in Π.
    int n_val = 0;      ///< Valence electron count (refocc sum).
    int n_ao = 0;       ///< AO count (s=1, p=3, d=5 per shell).
    double cxb = 0; ///< Halogen-bond donor strength [Hartree].
    // CN shift subtracted from the level [Hartree]. H has two s shells.
    double kcn[3] = {-0.006 * level[0], (ang[1] == 0 ? -0.006 : 0.003) * level[1], 0.005 * level[2]};
};

/// @brief Keep H, C, N, O, P, S first: CM5 uses the solvent column to index these radii.
inline constexpr Gfn1Element kGfn1Elements[] = {
    // H: 1s (valence) + 2s (polarization). shpoly s = 0.
    {1,
     2,
     {0, 0},
     {1, 2},
     {4, 3},
     {-10.923452 * kXtbEvInHartree, -2.171902 * kXtbEvInHartree},
     {1.207940, 1.993207},
     {0.0, 0.0},
     {1.0, 0.0},
     {1.0, 1.0},
     {true, false},
     0.470099,
     0.0,
     1.116244,
     2.209700,
     2.20,
     0.32,
     1,
     2},
    // C: 2s + 2p.
    {6,
     2,
     {0, 1},
     {2, 2},
     {6, 6},
     {-13.587210 * kXtbEvInHartree, -10.052785 * kXtbEvInHartree},
     {1.960324, 1.832096},
     {-7.082170 * 0.01, 0.812216 * 0.01},
     {2.0, 2.0},
     {1.0, 1.0 - 0.0471181},
     {true, true},
     0.479988,
     1.053856 * 0.1,
     4.428763,
     1.281954,
     2.55,
     0.75,
     4,
     4},
    // N: 2s + 2p.
    {7,
     2,
     {0, 1},
     {2, 2},
     {6, 6},
     {-20.058000 * kXtbEvInHartree, -12.889326 * kXtbEvInHartree},
     {2.050067, 2.113682},
     {-12.745585 * 0.01, -1.428367 * 0.01},
     {2.0, 3.0},
     {1.0, 1.0 + 0.0315090},
     {true, true},
     0.476106,
     0.042507 * 0.1,
     5.498808,
     1.727773,
     3.04,
     0.71,
     5,
     4},
    // O: 2s + 2p.
    {8,
     2,
     {0, 1},
     {2, 2},
     {6, 6},
     {-23.398376 * kXtbEvInHartree, -17.886554 * kXtbEvInHartree},
     {2.345365, 2.153060},
     {-13.729047 * 0.01, -4.453341 * 0.01},
     {2.0, 4.0},
     {1.0, 1.0 + 0.0374608},
     {true, true},
     0.583349,
     -0.005102 * 0.1,
     5.171786,
     2.004253,
     3.44,
     0.64,
     6,
     4},
    // P and S: 3s + 3p + 3d. The empty d shell uses valence scaling.
    {15,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-18.865587 * kXtbEvInHartree, -9.386464 * kXtbEvInHartree, -0.673989 * kXtbEvInHartree},
     {1.993165, 1.826973, 1.293345},
     {-0.16118985, -0.02241189, 0.30984577},
     {2, 3, 0},
     {1, 0.7469125, 1},
     {true, true, true},
     0.798319,
     0.15,
     15.249559,
     1.067197,
     2.19,
     1.09,
     5,
     9},
    {16,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-23.819013 * kXtbEvInHartree, -12.120136 * kXtbEvInHartree, -1.711261 * kXtbEvInHartree},
     {2.506934, 1.992775, 1.964867},
     {-0.16989922, -0.06067779, 0.16248395},
     {2, 4, 0},
     {1, 0.8321853, 1},
     {true, true, true},
     0.643959,
     0.15,
     15.100323,
     1.200803,
     2.58,
     1.04,
     6,
     9},
    // F and Cl: seven valence electrons. Cl uses valence scaling for 3d.
    {9,
     2,
     {0, 1},
     {2, 2},
     {6, 6},
     {-24.776175 * kXtbEvInHartree, -17.274415 * kXtbEvInHartree},
     {2.968015, 2.256959},
     {-0.03921613, -0.11422491},
     {2, 5},
     {1, 0.9172648},
     {true, true},
     0.788194,
     0.1615037,
     6.931741,
     2.507078,
     3.98,
     0.60,
     7,
     4},
    {17,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {6, 6, 4},
     {-24.452163 * kXtbEvInHartree, -12.883714 * kXtbEvInHartree, -1.190095 * kXtbEvInHartree},
     {2.847946, 2.077534, 1.932463},
     {-0.09341919, -0.08499805, 0.13088867},
     {2, 5, 0},
     {1, 0.5518159, 1},
     {true, true, true},
     0.519712,
     0.1,
     17.,
     1.404155,
     3.16,
     1.00,
     7,
     9},
    // Br and I: the unoccupied nd orbitals use the same scaling as Cl 3d.
    {35,
     3,
     {0, 1, 2},
     {4, 4, 4},
     {6, 6, 4},
     {-19.875752 * kXtbEvInHartree, -12.818655 * kXtbEvInHartree, -3.348113 * kXtbEvInHartree},
     {2.886237, 2.190987, 1.789395},
     {-0.17815502, -0.14058044, 0.05468245},
     {2, 5, 0},
     {1, 0.855998, 0.9},
     {true, true, true},
     0.732530,
     -0.05,
     35.,
     1.153580,
     2.96,
     1.17,
     7,
     9,
     0.381742 * 0.1},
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
     -0.05,
     53.,
     0.949181,
     2.66,
     1.36,
     7,
     9,
     0.321944 * 0.1},
    // B: 2s + 2p.
    {5,
     2,
     {0, 1},
     {2, 2},
     {6, 6},
     {-12.497913 * kXtbEvInHartree, -7.604923 * kXtbEvInHartree},
     {1.667617, 1.495078},
     {-0.07088823, 0.00655877},
     {2, 1},
     {1, 1.0165643},
     {true, true},
     0.340530,
     0.13,
     4.458376,
     1.093544,
     2.04,
     0.84,
     3,
     4,
     0.0,
     {0, 0}}, // B has no coordination shift on either level.
    // Si: 3s + 3p + 3d. The empty 3d shell uses valence scaling.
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
     0.15,
     16.898359,
     0.948165,
     1.90,
     1.14,
     4,
     9},
};

/// @brief Global GFN1 Hamiltonian / D3 / repulsion numbers.
inline constexpr double kGfn1Ks = 1.85;
inline constexpr double kGfn1Kp = 2.25;
inline constexpr double kGfn1Kd = 2.00;
inline constexpr double kGfn1Ksp = 2.08;
inline constexpr double kGfn1Kdiff = 2.85;      ///< Polarization-shell k.
inline constexpr double kGfn1KEn = -7.0e-3;     ///< Electronegativity scale.
/// @brief Non-unit valence pair factors, indexed by increasing atomic number.
struct Gfn1Pair
{
    int first, second;
    double scale;
};
inline constexpr Gfn1Pair kGfn1Pairs[] = {
    {1, 1, 0.96},
    {1, 5, 0.95},
    {1, 7, 1.04},
    {5, 15, 0.97},
    {7, 14, 1.01},
};
inline constexpr double kGfn1GExp = 2.0;        ///< Klopman–Ohno exponent.
inline constexpr double kGfn1RepKExp = 1.5;     ///< Repulsion R^kexp.
inline constexpr double kGfn1D3s6 = 1.0;
inline constexpr double kGfn1D3s8 = 2.4;
inline constexpr double kGfn1D3a1 = 0.63;
inline constexpr double kGfn1D3a2 = 5.0;
inline constexpr double kGfn1D3k1 = 16.0;       ///< D3 CN steepness.

} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
