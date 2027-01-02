/// @file cpu/semiempirical/basis_data/gfn2_xtb_tables.h
/// @brief Static GFN2-xTB element parameters (H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I). Bannwarth, Ehlert,
///        Grimme, JCTC 2019.
#pragma once

#include <cstddef>

namespace ATV
{
namespace cpu
{
namespace semiempirical
{
namespace basis_data
{

/// @brief One GFN2-xTB element row (valence shells ≤ 3).
struct Gfn2ElementRow
{
    int z = 0;            ///< Atomic number.
    int n_shell = 0;      ///< Number of valence shells.
    int l[3]{};           ///< Angular momentum per shell (0=s, 1=p, 2=d).
    int pqn[3]{};         ///< Principal quantum number per shell.
    int n_prim[3]{};      ///< STO-nG primitive count per shell.
    double zeta[3]{};     ///< Slater exponent per shell (dimensionless).
    double level[3]{};    ///< Atomic level ε [eV] (converted to Eh at use).
    double kcn[3]{};      ///< CN shift of ε [eV].
    double shpoly[3]{};   ///< Distance polynomial.
    double refocc[3]{};   ///< Reference occupation per shell [e].
    double hubbard = 0;   ///< Isotropic hardness [Eh].
    double lgam[3]{};     ///< Shell Hubbard scale (1 + Δ).
    double gam3 = 0;      ///< Third-order Hubbard derivative [Eh] (s-scale).
    double alpha_rep = 0; ///< Repulsion exponent α.
    double zeff = 0;      ///< Effective nuclear charge for repulsion.
    double dkernel = 0;   ///< Dipole AXC kernel [Eh].
    double qkernel = 0;   ///< Quadrupole AXC kernel [Eh].
    double mprad = 0;     ///< AES base damping radius [Bohr].
    double mpvcn = 0;     ///< AES valence CN.
    double en = 0;        ///< Pauling electronegativity.
    double rcov = 0;      ///< Pyykkö covalent radius [Å] (CN', ×4/3).
    /// H⁰ polynomial radius [Å], independent of the CN radius.
    double rpoly = 0;
    bool supports_lattice = false; ///< Verified for periodic calculations.
};

/// @brief GFN2-xTB H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I.
inline constexpr Gfn2ElementRow kGfn2Elements[] = {
    // H
    {1,
     1,
     {0, 0},
     {1, 0},
     {3, 0},
     {1.230000, 0},
     {-10.707211, 0},
     {-0.0500000, 0},
     {-0.00953618, 0},
     {1.0, 0},
     0.405771,
     {1.0, 1.0},
     0.080000,
     2.213717,
     1.105388,
     0.05563889,
     0.00027431,
     1.4,
     1.0,
     2.20,
     0.32,
     0.32,
     true},
    // Li
    {3,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {0.750060, 0.557848},
     {-4.900000, -2.217789},
     {0.1620836, -0.0623876},
     {-0.04750398, 0.20424920},
     {1, 0},
     0.245006,
     {1, 1.1972612},
     0.1303821,
     0.475307,
     1.289367,
     -0.005,
     0.0002,
     5.0,
     1,
     0.98,
     1.20,
     1.30},
    // B
    {5,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {1.479444, 1.479805},
     {-9.224376, -7.419002},
     {0.0120462, -0.0141086},
     {-0.05183150, -0.02453322},
     {2, 1},
     0.513556,
     {1, 1.399408},
     0.0946104,
     1.373856,
     7.192431,
     -0.00481186,
     -0.00058228,
     5.0,
     3,
     2.04,
     0.77,
     0.84},
    // C
    {6,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {2.096432, 1.800000},
     {-13.970922, -10.063292},
     {-0.0102144, 0.0161657},
     {-0.02294321, -0.00271102},
     {1.0, 3.0},
     0.538015,
     {1.0, 1.1056358},
     0.150000,
     1.247655,
     4.231078,
     -0.00411674,
     0.00213583,
     3.0,
     3.0,
     2.55,
     0.75,
     0.75,
     true},
    // N
    {7,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {2.339881, 2.014332},
     {-16.686243, -12.523956},
     {-0.1955336, 0.0561076},
     {-0.08506003, -0.02504201},
     {1.5, 3.5},
     0.461493,
     {1.0, 1.1164892},
     -0.0639780,
     1.682689,
     5.242592,
     0.03521273,
     0.02026786,
     1.9,
     3.0,
     3.04,
     0.71,
     0.71,
     true},
    // O
    {8,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {2.439742, 2.137023},
     {-20.229985, -15.503117},
     {0.0117826, -0.0145102},
     {-0.14955291, -0.03350819},
     {2.0, 4.0},
     0.451896,
     {1.0, 1.1497020},
     -0.0517134,
     2.165712,
     5.784415,
     -0.04935670,
     -0.00310828,
     1.8,
     2.0,
     3.44,
     0.63,
     0.64,
     true},
    // F (Z = 9).
    {9,
     2,
     {0, 1},
     {2, 2},
     {4, 4},
     {2.416361, 2.308399},
     {-23.458179, -15.746583},
     {0.0394362, -0.0538373},
     {-0.13011924, -0.12300828},
     {2.0, 5.0},
     0.531518,
     {1.0, 1.1677376},
     0.1426212,
     2.421394,
     7.021486,
     -0.08339183,
     -0.00245955,
     2.4,
     1.0,
     3.98,
     0.64,
     0.60,
     true},
    // Na
    {11,
     2,
     {0, 1},
     {3, 3},
     {4, 4},
     {0.763787, 0.573553},
     {-4.546934, -1.332719},
     {-0.0042211, -0.0144323},
     {-0.04033495, 0.20873908},
     {1, 0},
     0.271056,
     {1, 1.1018894},
     0.1798727,
     0.572728,
     5.244917,
     0.0,
     0.0002,
     5.0,
     1,
     0.93,
     1.40,
     1.60},
    // P and S. KCN and GAM3 scaled by 0.1, POLY and AXC by 0.01.
    {15,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {4, 4, 3},
     {1.816945, 1.903247, 1.167533},
     {-17.518756, -9.842286, -0.444893},
     {0.0547610, -0.0489930, 0.2429507},
     {-0.19831771, -0.05515577, 0.26397535},
     {1.5, 3.5, 0},
     0.297739,
     {1, 0.844194, 0.65},
     0.0711291,
     1.143343,
     19.683502,
     0.02110225,
     0.00028679,
     2.1,
     3,
     2.19,
     1.10,
     1.09,
     true},
    {16,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {4, 4, 3},
     {1.981333, 2.025643, 1.702555},
     {-20.029654, -11.377694, -0.420282},
     {-0.0256951, -0.0098465, 0.2007690},
     {-0.25855520, -0.08048064, 0.25993857},
     {2, 4, 0},
     0.339971,
     {1, 0.8914134, 0.75},
     -0.0501722,
     1.214553,
     14.995090,
     -0.00151117,
     0.00442859,
     3.1,
     3,
     2.58,
     1.02,
     1.04,
     true},
    // Cl
    {17,
     3,
     {0, 1, 2},
     {3, 3, 3},
     {4, 4, 3},
     {2.485265, 2.199650, 2.476089},
     {-29.278781, -12.673758, -0.240338},
     {0.0617972, -0.0181618, 0.1672768},
     {-0.16562004, -0.06986430, 0.38045622},
     {2, 5, 0},
     0.248514,
     {1, 1.49894, 1.5},
     0.1495483,
     1.577144,
     17.353134,
     -0.02536958,
     0.00122783,
     2.5,
     1,
     3.16,
     0.99,
     1.00},
    // Br
    {35,
     3,
     {0, 1, 2},
     {4, 4, 4},
     {4, 4, 3},
     {2.077587, 2.263120, 1.845038},
     {-23.583718, -12.588824, 0.047980},
     {0.0006150, -0.0058347, 0.2250180},
     {-0.25005079, -0.14520078, 0.36614038},
     {2, 5, 0},
     0.261253,
     {1, 1.5203002, 1.4},
     0.130000,
     1.296174,
     32.845361,
     -0.01088586,
     0.00216935,
     4.0,
     1,
     2.96,
     1.14,
     1.17},
    // I
    {53,
     3,
     {0, 1, 2},
     {5, 5, 5},
     {4, 4, 3},
     {2.159500, 2.308379, 1.691185},
     {-20.949407, -12.180159, -0.266596},
     {-0.0506150, 0.0084766, 0.3077127},
     {-0.26957547, -0.14183312, 0.28211905},
     {2, 5, 0},
     0.383124,
     {1, 0.9661265, 1.3},
     0.120000,
     1.017946,
     63.319176,
     -0.00603648,
     0.00069660,
     5.0,
     1,
     2.66,
     1.32,
     1.36},
};

/// @brief Global GFN2 Hamiltonian scales.
inline constexpr double kGfn2Coupling[3][3] = {{1.85, 2.04, 2.0}, {2.04, 2.23, 2.0}, {2.0, 2.0, 2.23}};
inline constexpr double kGfn2ThirdOrder[3] = {1, 0.5, 0.25};
inline constexpr double kGfn2Wexp = 0.5;
inline constexpr double kGfn2Enscale = 0.02;
inline constexpr double kGfn2Gexp = 2.0;
inline constexpr double kGfn2Kexp = 1.5;
inline constexpr double kGfn2KexpLight = 1.0;
inline constexpr double kGfn2Rexp = 1.0;
inline constexpr double kGfn2AesDmp3 = 3.0;
inline constexpr double kGfn2AesDmp5 = 4.0;
inline constexpr double kGfn2AesShift = 1.2;
inline constexpr double kGfn2AesKexp = 4.0;
inline constexpr double kGfn2AesRmax = 5.0;
/// GFN2 CN' double-exponential counting (k_a, k_b, radius shift [Bohr]).
inline constexpr double kGfn2CnKa = 10.0;
inline constexpr double kGfn2CnKb = 20.0;
inline constexpr double kGfn2CnShift = 2.0;
inline constexpr double kGfn2D4S6 = 1.0;
inline constexpr double kGfn2D4S8 = 2.7;
inline constexpr double kGfn2D4A1 = 0.52;
inline constexpr double kGfn2D4A2 = 5.0;
inline constexpr double kGfn2D4S9 = 5.0;

} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
