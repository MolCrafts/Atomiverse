/// @file cpu/scf/grid.cpp
/// @brief Molecular integration grid with radial and Lebedev quadrature and Becke cells.

#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/lebedev_data.h"

#include <type_traits>
#include <xsimd/xsimd.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iterator>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::scf
{

// ── Bragg-Slater atomic radii (Bohr) ────────────────────────────────────

/// @brief Bragg-Slater atomic radius for element Z, returned in Bohr.
///
/// Radii for Z = 1..86 (H through Rn): Slater (1964) crystal radii (J.C.
/// Slater, JCP 41, 3199 (1964), DOI 10.1063/1.1725697) converted from Angstrom,
/// except 0.35 A for H (not Slater's 0.25 A covalent radius) and Bondi-style
/// radii for the noble gases up to Kr. The radii enter the partition of space,
/// so another table shifts total energies by up to mHa.
///
/// Throws std::invalid_argument for Z < 1 or Z > 103.
///
/// @param Z Atomic number (1 <= Z <= 103).
/// @return Bragg-Slater radius in Bohr.
double bragg_slater_radius(int Z)
{
    static constexpr double kA2B = units::kAngstromInBohr;
    constexpr int kMaxZ = std::tuple_size_v<internal::BeckeGrid::AtomicTemplates> - 1;
    // clang-format off
    static constexpr double radii[] = {
        0.00 * kA2B,  //  0  placeholder (unused)
        // ── Z = 1..36 ─────────────────────────────────────────────
        0.35 * kA2B,  //  1  H   [non-bonded value; Slater gives 0.25 A]
        1.40 * kA2B,  //  2  He  [noble-gas value]
        1.45 * kA2B,  //  3  Li
        1.05 * kA2B,  //  4  Be
        0.85 * kA2B,  //  5  B
        0.70 * kA2B,  //  6  C
        0.65 * kA2B,  //  7  N
        0.60 * kA2B,  //  8  O
        0.50 * kA2B,  //  9  F
        1.50 * kA2B,  // 10  Ne  [noble-gas value]
        1.80 * kA2B,  // 11  Na
        1.50 * kA2B,  // 12  Mg
        1.25 * kA2B,  // 13  Al
        1.10 * kA2B,  // 14  Si
        1.00 * kA2B,  // 15  P
        1.00 * kA2B,  // 16  S
        1.00 * kA2B,  // 17  Cl
        1.80 * kA2B,  // 18  Ar  [noble-gas value]
        2.20 * kA2B,  // 19  K
        1.80 * kA2B,  // 20  Ca
        1.60 * kA2B,  // 21  Sc
        1.40 * kA2B,  // 22  Ti
        1.35 * kA2B,  // 23  V
        1.40 * kA2B,  // 24  Cr
        1.40 * kA2B,  // 25  Mn
        1.40 * kA2B,  // 26  Fe
        1.35 * kA2B,  // 27  Co
        1.35 * kA2B,  // 28  Ni
        1.35 * kA2B,  // 29  Cu
        1.35 * kA2B,  // 30  Zn
        1.30 * kA2B,  // 31  Ga
        1.25 * kA2B,  // 32  Ge
        1.15 * kA2B,  // 33  As
        1.15 * kA2B,  // 34  Se
        1.15 * kA2B,  // 35  Br
        1.90 * kA2B,  // 36  Kr  [noble-gas value]
        // ── Period 5 ─────────────────────────────────────────────
        2.35 * kA2B,  // 37  Rb                [Slater 1964]
        2.00 * kA2B,  // 38  Sr                [Slater 1964]
        1.80 * kA2B,  // 39  Y                 [Slater 1964]
        1.55 * kA2B,  // 40  Zr                [Slater 1964]
        1.45 * kA2B,  // 41  Nb                [Slater 1964]
        1.45 * kA2B,  // 42  Mo                [Slater 1964]
        1.35 * kA2B,  // 43  Tc                [Slater 1964]
        1.30 * kA2B,  // 44  Ru                [Slater 1964]
        1.35 * kA2B,  // 45  Rh                [Slater 1964]
        1.40 * kA2B,  // 46  Pd                [Slater 1964]
        1.60 * kA2B,  // 47  Ag                [Slater 1964]
        1.55 * kA2B,  // 48  Cd                [Slater 1964]
        1.55 * kA2B,  // 49  In                [Slater 1964]
        1.45 * kA2B,  // 50  Sn                [Slater 1964]
        1.45 * kA2B,  // 51  Sb                [Slater 1964]
        1.40 * kA2B,  // 52  Te                [Slater 1964]
        1.40 * kA2B,  // 53  I                 [Slater 1964]
        1.08 * kA2B,  // 54  Xe                [Clementi 1967]
        // ── Period 6 ─────────────────────────────────────────────
        2.60 * kA2B,  // 55  Cs                [Slater 1964]
        2.15 * kA2B,  // 56  Ba                [Slater 1964]
        1.95 * kA2B,  // 57  La                [Slater 1964]
        1.85 * kA2B,  // 58  Ce                [Slater 1964]
        1.85 * kA2B,  // 59  Pr                [Slater 1964]
        1.85 * kA2B,  // 60  Nd                [Slater 1964]
        1.85 * kA2B,  // 61  Pm                [Slater 1964]
        1.85 * kA2B,  // 62  Sm                [Slater 1964]
        1.85 * kA2B,  // 63  Eu                [Slater 1964]
        1.80 * kA2B,  // 64  Gd                [Slater 1964]
        1.75 * kA2B,  // 65  Tb                [Slater 1964]
        1.75 * kA2B,  // 66  Dy                [Slater 1964]
        1.75 * kA2B,  // 67  Ho                [Slater 1964]
        1.75 * kA2B,  // 68  Er                [Slater 1964]
        1.75 * kA2B,  // 69  Tm                [Slater 1964]
        1.75 * kA2B,  // 70  Yb                [Slater 1964]
        1.75 * kA2B,  // 71  Lu                [Slater 1964]
        1.55 * kA2B,  // 72  Hf                [Slater 1964]
        1.45 * kA2B,  // 73  Ta                [Slater 1964]
        1.35 * kA2B,  // 74  W                 [Slater 1964]
        1.35 * kA2B,  // 75  Re                [Slater 1964]
        1.30 * kA2B,  // 76  Os                [Slater 1964]
        1.35 * kA2B,  // 77  Ir                [Slater 1964]
        1.35 * kA2B,  // 78  Pt                [Slater 1964]
        1.35 * kA2B,  // 79  Au                [Slater 1964]
        1.50 * kA2B,  // 80  Hg                [Slater 1964]
        1.90 * kA2B,  // 81  Tl                [Slater 1964]
        1.80 * kA2B,  // 82  Pb                [Slater 1964]
        1.60 * kA2B,  // 83  Bi                [Slater 1964]
        1.90 * kA2B,  // 84  Po                [Slater 1964]
        1.50 * kA2B,  // 85  At                [Cordero 2008]
        1.20 * kA2B,  // 86  Rn                [Clementi 1967]
        // Extended Bragg radii [Å] for the seventh-period quadrature.
        1.80 * kA2B, 2.15 * kA2B, 1.95 * kA2B,  // Fr, Ra, Ac
        1.80 * kA2B, 1.80 * kA2B,                // Th, Pa
        1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B,  // U–Am
        1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B,  // Cm–Es
        1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B, 1.75 * kA2B,  // Fm–Lr
    };
    // clang-format on
    static_assert(std::size(radii) == kMaxZ + 1);
    if (Z < 1 || Z > kMaxZ)
    {
        throw std::invalid_argument("bragg_slater_radius: unsupported element Z=" + std::to_string(Z) +
                                    ". Supported range: Z=1..103");
    }
    return radii[Z];
}

namespace
{

// Treutler-Ahlrichs ξ (H through Lr).
double treutler_ahlrichs_xi(int Z, GridLevel level)
{
    static constexpr double xi[] = {
        1.0,  0.8, 0.9, 1.8, 1.4, 1.3,  1.1,  0.9,  0.9, 0.9,  0.9, 1.4, 1.3, 1.3, 1.2, 1.1, 1.0,  1.0,
        1.0,  1.5, 1.4, 1.3, 1.2, 1.2,  1.2,  1.2,  1.2, 1.2,  1.1, 1.1, 1.1, 1.1, 1.0, 0.9, 0.9,  0.9,
        0.9,  2.0, 1.7, 1.5, 1.5, 1.35, 1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2, 1.2, 1.15, 1.15,
        1.15, 2.5, 2.2, 2.5, 1.5, 1.5,  1.5,  1.5,  1.5, 1.5,  1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,  1.5,
        1.5,  1.5, 1.5, 1.5, 1.5, 1.5,  1.5,  1.5,  1.5, 1.5,  1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.1,  3.685, // Fr, Ra, Ac
        1.5,  1.5, 1.5, 1.5, 1.5, 1.5,  1.5,                                                              // Th–Cm
        1.5,  1.5, 1.5, 1.5, 1.5, 1.5,  1.5};                                                             // Bk–Lr
    static_assert(std::size(xi) == std::tuple_size_v<internal::BeckeGrid::AtomicTemplates>);
    // The uniform grids use an unscaled transform beyond Kr.
    return Z > 36 && level != GridLevel::Fine ? 1.0 : xi[Z];
}

// Radii [Bohr] of the pruning regions: the table above, except for the heaviest halogen and noble gases.
double bragg_radius(int Z)
{
    switch (Z)
    {
    case 54:
    case 86:
        return 2.10 * units::kAngstromInBohr;
    case 85:
        return 1.45 * units::kAngstromInBohr;
    default:
        return bragg_slater_radius(Z);
    }
}

// ── Treutler-Ahlrichs (M4) radial quadrature ──────────────────────────
//
// Reference: O. Treutler and R. Ahlrichs, "Efficient molecular
// numerical integration schemes", J. Chem. Phys. 102, 346 (1995),
// DOI 10.1063/1.469408 -- specifically the "M4" mapping in eq. (10).
//
// Uses Gauss-Chebyshev points on (-1, 1) mapped to r ∈ (0, ∞) via:
//   r = -xi/ln(2) * (1+x)^0.6 * ln((1-x)/2)
// where xi is an atom-specific scaling factor (see treutler_ahlrichs_xi).
//
// The returned RadialPoint.w already includes the r² Jacobian, so the
// 3D-space integral of f(r) over the radial axis is sum_i w_i * f(r_i) after
// inserting the solid angle. Fine includes 4*pi here, and keeps the
// multiplication order.
std::vector<RadialPoint> radial_grid_treutler_ahlrichs(int n, int Z, GridLevel level)
{
    std::vector<RadialPoint> pts(n);
    double xi = treutler_ahlrichs_xi(Z, level);
    double ln2 = xi / std::numbers::ln2;
    double step = units::pi / (n + 1);

    // Loop i=0..n-1 with x=cos((i+1)*step), then reverse, so r is ascending and
    // r[0] is the smallest radius.
    for (int i = 0; i < n; ++i)
    {
        double angle = (i + 1) * step;
        double x = std::cos(angle);
        double sin_angle = std::sin(angle);
        double one_plus_x = 1.0 + x;
        double one_minus_x = 1.0 - x;
        double pow_term = std::pow(one_plus_x, 0.6);
        double log_term = std::log(one_minus_x / 2.0);

        auto& point = pts[n - 1 - i];
        point.r = -ln2 * pow_term * log_term;
        // dr/di including the Chebyshev quadrature weight sin(angle)*step:
        // d/dx [-ln2 (1+x)^0.6 ln((1-x)/2)]
        //     = -ln2 [0.6 (1+x)^(-0.4) ln((1-x)/2) + (1+x)^0.6 / (1-x) * (-1)]
        //     = ln2 (1+x)^0.6 [-0.6/(1+x) ln((1-x)/2) + 1/(1-x)]
        const double dr = step * sin_angle * ln2 * pow_term * (-0.6 / one_plus_x * log_term + 1.0 / one_minus_x);
        const double r2 = point.r * point.r;
        point.w = level == GridLevel::Fine ? (4.0 * units::pi * r2) * dr : r2 * dr;
    }
    return pts;
}

} // namespace

// ── Euler-Maclaurin radial quadrature (SG-1 parent grid) ────────────────
// Reference: Gill, Johnson & Pople, Chem. Phys. Lett. 209, 506 (1993),
// using the Murray-Handy-Laming Euler-Maclaurin mapping that the SG-1
// EML-(50,194) parent grid is built on (Mol. Phys. 78, 997 (1993)):
//   r_i = R * i^2 / (n + 1 - i)^2,        i = 1..n
//   dr/di = R * 2 i (n+1) / (n + 1 - i)^3
// The integration node weight is uniform (1) on the i-grid; the returned
// RadialPoint.w already folds in the r^2 Jacobian so the 3-space integral
// of f(r) is sum_i w_i * f(r_i) after the 4*pi * angular-weight factor.

std::vector<RadialPoint> radial_grid_euler_maclaurin(int n, double R)
{
    std::vector<RadialPoint> pts(n);
    const auto np1 = static_cast<double>(n + 1);
    for (int idx = 0; idx < n; ++idx)
    {
        const auto i = static_cast<double>(idx + 1); // i = 1..n
        const double denom = np1 - i;
        const double r = R * i * i / (denom * denom);
        // dr/di = R * 2 i (n+1) / (n+1-i)^3
        const double dr_di = R * 2.0 * i * np1 / (denom * denom * denom);
        pts[idx].r = r;
        pts[idx].w = r * r * dr_di; // uniform node weight = 1
    }
    return pts;
}

// ── Becke partitioning ──────────────────────────────────────────────────
//
// Becke, JCP 88, 2547 (1988). The switching function is
//   s(mu) = 1/2 [1 - f(f(f(mu)))],  f(mu) = (3/2) mu - (1/2) mu^3.
//
// The atomic-size adjustment is grid-level dependent:
//   - GridLevel::SG0 / SG1 use the original Becke 1988 heteronuclear
//     adjustment: chi = R_A/R_B, u = (chi-1)/(chi+1),
//     a = u/(u^2-1), clamped to |a| <= 1/2.
//   - GridLevel::Fine uses the Treutler-Ahlrichs adjustment (JCP 102, 346
//     (1995)): with rad = sqrt(BRAGG_RADII[Z]), a_ij = (1/4)(rad_j/rad_i -
//     rad_i/rad_j), clamped to |a| <= 1/2.
// In all cases the adjustment is nu = mu + a (1 - mu^2).

namespace
{

// Becke step function: f(μ) = 1.5μ - 0.5μ³ (one iteration).
template <class V>
V becke_step(V mu)
{
    return (3.0 - mu * mu) * mu * 0.5;
}

// Both partition and response use the same level-dependent size adjustment.
double becke_size_adjust(int Z_a, int Z_b, GridLevel level)
{
    double a = 0.0;
    if (level == GridLevel::Fine)
    {
        // Treutler-Ahlrichs adjustment.
        const double rad_a = std::sqrt(bragg_radius(Z_a));
        const double rad_b = std::sqrt(bragg_radius(Z_b));
        a = 0.25 * (rad_b * (1.0 / rad_a) - rad_a * (1.0 / rad_b));
    }
    else
    {
        // Original Becke-1988 heteronuclear adjustment.
        const double chi = bragg_slater_radius(Z_a) / bragg_slater_radius(Z_b);
        const double u = (chi - 1.0) / (chi + 1.0);
        a = u / (u * u - 1.0);
    }
    return std::max(-0.5, std::min(0.5, a));
}

// Becke cell weights at r. Fine returns the raw cell products and
// reciprocal sum separately to preserve the rounding of the weights. The other
// grids normalize in place and return 1.
double becke_raw_weights(const native::Atom* atoms, int natm, double rx, double ry, double rz, double* weights,
                         GridLevel level = GridLevel::SG0)
{
    if (natm == 1)
    {
        weights[0] = 1.0;
        return 1.0;
    }

    // Compute distances from grid point to each atom
    std::vector<double> dist(natm);
    for (int a = 0; a < natm; ++a)
    {
        double dx = rx - atoms[a].pos[0];
        double dy = ry - atoms[a].pos[1];
        double dz = rz - atoms[a].pos[2];
        dist[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    // Compute inter-atomic distances
    // R_AB = |R_A - R_B|
    // μ_AB = (r_A - r_B) / R_AB  (elliptical coordinate)

    // Initialize raw Becke weights to 1
    for (int a = 0; a < natm; ++a)
        weights[a] = 1.0;

    const bool fine_level = level == GridLevel::Fine;
    for (int a = 0; a < natm; ++a)
    {
        const int first = fine_level ? 0 : a + 1;
        const int last = fine_level ? a : natm;
        for (int b = first; b < last; ++b)
        {
            double dx = atoms[a].pos[0] - atoms[b].pos[0];
            double dy = atoms[a].pos[1] - atoms[b].pos[1];
            double dz = atoms[a].pos[2] - atoms[b].pos[2];
            double R_AB = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (R_AB < 1e-14)
                continue;

            const double dr = dist[a] - dist[b];
            double mu = fine_level ? dr * (1.0 / R_AB) : dr / R_AB;
            mu += becke_size_adjust(atoms[a].Z, atoms[b].Z, level) * (1.0 - mu * mu);
            if (fine_level)
            {
                const double s = 0.5 * becke_step(becke_step(becke_step(mu)));
                weights[a] *= 0.5 - s;
                weights[b] *= 0.5 + s;
            }
            else
            {
                for (int iteration = 0; iteration < 3; ++iteration)
                    mu = 1.5 * mu - 0.5 * mu * mu * mu;
                weights[a] *= 0.5 * (1.0 - mu);
                weights[b] *= 0.5 * (1.0 + mu);
            }
        }
    }

    double total = 0;
    for (int a = 0; a < natm; ++a)
        total += weights[a];
    if (!fine_level)
    {
        if (total > 1e-30)
        {
            for (int a = 0; a < natm; ++a)
                weights[a] /= total;
        }
        return 1.0;
    }
    return 1.0 / total;
}

// Lebedev–Laikov degree 65, Dokl. Math. 59, 477 (1999). Each sorted
// representative generates its octahedral orbit by permutations and sign
// changes. Store weights per point, normalized to unit surface measure.
constexpr auto kLebedev1454 = [] {
    constexpr lebedev::Point orbits[] = {
        {0, 0, 1, 0.00007777160743261247},
        {0, 0.09418598501386242, 0.9955546194091857, 0.00040216804478749164},
        {0, 0.22906303958598634, 0.9734115901794209, 0.0005804871793945964},
        {0, 0.3736509839800554, 0.9275693732388626, 0.0006792151955945159},
        {0, 0.5156451470001471, 0.8568022422795103, 0.0007336741211286294},
        {0, 0.6471654776208398, 0.7623495553719372, 0.0007581866300989608},
        {0.03229290663413854, 0.03229290663413854, 0.9989566238642384, 0.0002841633806090617},
        {0.0459864291067551, 0.1564696098650355, 0.9866116305450149, 0.0005095708849247346},
        {0.05251989784120085, 0.2990189057758436, 0.9528007946676823, 0.0006380941145604121},
        {0.05611522095882537, 0.4438729938312456, 0.8943309495505728, 0.0007110120527658119},
        {0.05797589531445219, 0.5817218061802611, 0.8113190098702621, 0.0007489908329079235},
        {0.05855536302878518, 0.7058935009831749, 0.7058935009831749, 0.0007608261832033028},
        {0.08036733271462222, 0.08036733271462222, 0.993520097262594, 0.0004374419127053555},
        {0.09892878979686097, 0.219768202292533, 0.9705230712406773, 0.0005897558896594636},
        {0.1086964901822169, 0.3664108182313672, 0.9240823476861179, 0.0006817022032112776},
        {0.1140238465390513, 0.5096360901960365, 0.8528010424419851, 0.000733591872060122},
        {0.1164174423140873, 0.6419978471082389, 0.7578164312242328, 0.0007571363978689501},
        {0.1354289960531653, 0.1354289960531653, 0.9814876331651171, 0.0005417174740872172},
        {0.1555922309786647, 0.2831395121050332, 0.9463736441511913, 0.0006480105801792886},
        {0.1666224723456479, 0.4309422998598483, 0.8868628337578075, 0.0007130871582177445},
        {0.17230806070938, 0.5707324144834607, 0.8028539364494963, 0.0007478646640144802},
        {0.17407511799995667, 0.6963109410648741, 0.6963109410648741, 0.000758799180851873},
        {0.1938963861114426, 0.1938963861114426, 0.9616695809402753, 0.0006148000891358593},
        {0.213951023749525, 0.3456329466643087, 0.9136535588595259, 0.0006895815529822191},
        {0.224863234259254, 0.4921707755234567, 0.8409544896123137, 0.0007343017132279698},
        {0.2297523657550023, 0.6268724013144998, 0.7444762205068556, 0.000755038137792031},
        {0.2537343715011275, 0.2537343715011275, 0.9334011664005224, 0.0006664394485800704},
        {0.2725423573563777, 0.4063901697557691, 0.8721053224080826, 0.0007183448895756934},
        {0.2822301309727988, 0.5496032320255096, 0.7863093796453089, 0.0007472505965575118},
        {0.2852366729313007, 0.677731525168736, 0.677731525168736, 0.0007564767653292296},
        {0.313525143475257, 0.313525143475257, 0.8963280475460081, 0.000702503935692322},
        {0.3301937372343854, 0.4646337531215351, 0.8216371287565978, 0.0007371763661112059},
        {0.3376625140173426, 0.6027356673721295, 0.7229756163972347, 0.0007536906428909755},
        {0.3721558339375338, 0.3721558339375338, 0.8502941082546188, 0.0007268511789249627},
        {0.3858908414762617, 0.5196463388403083, 0.7622702545650107, 0.0007483517247053123},
        {0.39015504359588543, 0.6510679849127481, 0.6510679849127481, 0.0007553147174442808},
        {0.4286809575195696, 0.4286809575195696, 0.795276853253136, 0.0007422637534208629},
        {0.4387028039889501, 0.5707522908892223, 0.6941049432304436, 0.0007538257859800743},
        {0.4822510128282994, 0.4822510128282994, 0.7313466491699806, 0.0007509545035841214},
        {0.48773134571522136, 0.6172998195394274, 0.6172998195394274, 0.0007554088969774002},
        {0.5320679333566263, 0.5320679333566263, 0.6586405913601268, 0.0007548535057718401},
        {std::numbers::inv_sqrt3, std::numbers::inv_sqrt3, std::numbers::inv_sqrt3, 0.0007557646413004701},
    };
    std::array<lebedev::Point, 1454> points{};
    std::size_t index = 0;
    for (const auto& p : orbits)
    {
        std::array v{p.x, p.y, p.z};
        do
        {
            for (int i = 1; i >= (v[0] == 0 ? 1 : -1); i -= 2)
            {
                for (int j = 1; j >= (v[1] == 0 ? 1 : -1); j -= 2)
                {
                    for (int k = 1; k >= (v[2] == 0 ? 1 : -1); k -= 2)
                        points[index++] = {i * v[0], j * v[1], k * v[2], p.w};
                }
            }
        } while (std::ranges::next_permutation(v).found);
    }
    return points;
}();
static_assert(kLebedev1454.back().w > 0);

// SG-1 pruning alpha-quadruple (Gill-Johnson-Pople 1993). The four entries
// are alpha_1..alpha_4: the radial fractions r/R that delimit the 5
// Lebedev regions {6, 38, 86, 194, 86}.
struct SG1Alpha
{
    double a1, a2, a3, a4;
};

SG1Alpha sg1_alpha(int Z)
{
    if (Z <= 2)
        return {0.25, 0.5, 1.0, 4.5}; // H, He
    if (Z <= 10)
        return {0.1667, 0.5, 0.9, 3.5}; // Li-Ne
    return {0.1, 0.4, 0.8, 2.5};        // Na-Ar (and heavier)
}

// SG-1 atom-size radius: R = 1/2 * Bragg-Slater radius, EXCEPT hydrogen,
// which keeps the full Bragg-Slater radius (no 1/2 factor).
double sg1_atom_radius(int Z)
{
    double R = bragg_slater_radius(Z);
    return (Z == 1) ? R : 0.5 * R;
}

} // namespace

std::span<const lebedev::Point> internal::lebedev_grid(int count)
{
    static constexpr std::span<const lebedev::Point> rules[] = {
        lebedev::grid_6,   lebedev::grid_38,  lebedev::grid_50,  lebedev::grid_86,  lebedev::grid_110,
        lebedev::grid_194, lebedev::grid_266, lebedev::grid_302, lebedev::grid_350, lebedev::grid_434,
        lebedev::grid_590, lebedev::grid_770, kLebedev1454};
    for (const auto rule : rules)
    {
        if (std::ssize(rule) == count)
            return rule;
    }
    throw std::invalid_argument("Unsupported Lebedev point count " + std::to_string(count));
}

// ── lebedev_order_for_shell ─────────────────────────────────────────────

int lebedev_order_for_shell(GridLevel level, int Z, double r, double R, int radial_index, int n_radial,
                            int uniform_order)
{
    if (level == GridLevel::SG0)
    {
        return uniform_order;
    }

    (void)radial_index;
    (void)n_radial;

    if (level == GridLevel::SG1)
    {
        // 5-region pruning: orders {6, 38, 86, 194, 86} delimited by
        // alpha_1*R .. alpha_4*R, with R the SG-1 atom-size radius.
        const SG1Alpha a = sg1_alpha(Z);
        const double t = r / R;
        if (t < a.a1)
            return 6;
        if (t < a.a2)
            return 38;
        if (t < a.a3)
            return 86;
        if (t < a.a4)
            return 194;
        return 86;
    }

    // Fine: angular pruning in five radial regions.
    //
    //   leb_ngrid = LEBEDEV_NGRID[4:] = {38,50,74,86,110,146,170,194,
    //                                    230,266,302,350,434,590,770,...}
    //   leb_l     = [1, 3, idx-1, idx, idx-1]   (idx = index of n_ang)
    //   region    = sum(rads/r_atom > alphas[period])   in 0..4
    //   angs      = leb_ngrid[leb_l[region]]
    // with r_atom = BRAGG_RADII[Z] (full radius, no 1/2 factor, no
    // hydrogen exception), and the same SG-1 alpha quadruples.
    //
    // The maximum angular order n_ang depends on the period: periods 1-2
    // (Z<=10) -> order 29 -> 302 points; period 3 (Na-Ar) -> order 35 -> 434
    // points.
    //
    //   Z<=10 (periods 1-2): order 29 -> n_ang=302
    //          idx=10 -> leb_l=[1,3,9,10,9]  -> {50, 86, 266, 302, 266}
    //   Z=11.. (periods 3+):  _default_ang lvl-3 -> order 35 -> n_ang=434
    //          idx=12 -> leb_l=[1,3,11,12,11] -> {50, 86, 350, 434, 350}
    //
    // ANG_ORDER row 3 = {29,29,35,35,35,35,35}, so every period >= 3
    // uses order 35 -> 434.
    const SG1Alpha a = sg1_alpha(Z);
    const double t = r / R;
    int region = 0; // 0..4, = sum(t > alpha_i)
    if (t > a.a1)
        ++region;
    if (t > a.a2)
        ++region;
    if (t > a.a3)
        ++region;
    if (t > a.a4)
        ++region;

    static constexpr int light_orders[5] = {50, 86, 266, 302, 266};
    static constexpr int heavy_orders[5] = {50, 86, 350, 434, 350};
    return (Z > 10) ? heavy_orders[region] : light_orders[region];
}

// Keep atom-pair and atom-reduction order; SIMD lanes are independent points.
namespace
{
constexpr std::size_t grid_tile = 512;
using GridBuffer = std::vector<double, xsimd::aligned_allocator<double, 64>>;
using std::sqrt;

// Number of radial points by period.
int radial_count(GridLevel level, int z, int uniform_count)
{
    if (level == GridLevel::SG0)
        return uniform_count;
    if (level == GridLevel::SG1)
        return 50;
    return z <= 2 ? 50 : z <= 10 ? 75 : z <= 18 ? 80 : z <= 36 ? 90 : z <= 54 ? 95 : z <= 86 ? 100 : 105;
}

std::vector<GridPoint> atomic_points(GridLevel level, int z, int n_radial, int n_angular)
{
    const int nr = radial_count(level, z, n_radial);
    const double radius = level == GridLevel::SG1    ? sg1_atom_radius(z)
                          : level == GridLevel::Fine ? bragg_radius(z)
                                                     : bragg_slater_radius(z);
    const auto radial =
        level == GridLevel::SG1 ? radial_grid_euler_maclaurin(nr, radius) : radial_grid_treutler_ahlrichs(nr, z, level);
    std::vector<GridPoint> points;
    const auto uniform =
        level == GridLevel::SG0 ? internal::lebedev_grid(n_angular) : std::span<const lebedev::Point>{};
    points.reserve(static_cast<std::size_t>(nr) *
                   (uniform.empty() ? (level == GridLevel::Fine ? 434 : 194) : uniform.size()));
    for (int ir = 0; ir < nr; ++ir)
    {
        const auto& r = radial[ir];
        const auto angular =
            uniform.empty() ? internal::lebedev_grid(lebedev_order_for_shell(level, z, r.r, radius, ir, nr, n_angular))
                            : uniform;
        for (const auto& p : angular)
        {
            const double volume = (level == GridLevel::Fine ? r.w : 4.0 * units::pi * r.w) * p.w;
            points.push_back({r.r * p.x, r.r * p.y, r.r * p.z, 0.0, 0, volume});
        }
    }
    return points;
}

template <class V>
struct PointLanes
{
    using Value = V;
    V load(const double* p) const
    {
        if constexpr (std::is_same_v<V, double>)
        {
            return *p;
        }
        else
        {
            return V::load_unaligned(p);
        }
    }
    void store(double* p, V v) const
    {
        if constexpr (std::is_same_v<V, double>)
        {
            *p = v;
        }
        else
        {
            v.store_unaligned(p);
        }
    }
};
template <class F>
void point_lanes(std::size_t count, F&& f)
{
    using V = xsimd::batch<double>;
    std::size_t i = 0;
    for (; i + V::size <= count; i += V::size)
        f(i, PointLanes<V>{});
    for (; i < count; ++i)
        f(i, PointLanes<double>{});
}
template <class V>
V response_inverse(V x)
{
    if constexpr (std::is_same_v<V, double>)
    {
        return std::abs(x) > 1e-14 ? 1.0 / x : 0.0;
    }
    else
    {
        const auto active = xsimd::abs(x) > V(1e-14);
        return xsimd::select(active, V(1.0) / xsimd::select(active, x, V(1.0)), V(0.0));
    }
}

struct GridTile
{
    std::size_t start, count;
    int parent;
};
// Response tiles never cross a parent boundary; they also support arbitrary
// caller subsets, including a single point and short final SIMD lanes.
std::vector<GridTile> response_tiles(const GridPoint* points, std::size_t count)
{
    std::vector<GridTile> tiles;
    for (std::size_t start = 0; start < count;)
    {
        std::size_t stop = start + 1;
        while (stop < count && stop - start < grid_tile && points[stop].parent_atom == points[start].parent_atom)
            ++stop;
        tiles.push_back({start, stop - start, points[start].parent_atom});
        start = stop;
    }
    return tiles;
}
} // namespace

internal::BeckeGrid::BeckeGrid(const native::Atom* atoms, int natm, GridLevel level) : level_(level)
{
    if (natm < 0 || (natm && !atoms))
        throw std::invalid_argument("BeckeGrid: invalid atom array");
    if (natm)
        atoms_.assign(atoms, atoms + natm);
    pairs_.reserve(static_cast<std::size_t>(natm) * (natm > 0 ? natm - 1 : 0) / 2);
    for (const auto& atom : atoms_)
        (void)bragg_slater_radius(atom.Z);
    // The non-response partition has a different pair orientation. Response always uses
    // the lower triangle.
    for (int a = 0; a < natm; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const double x = atoms[a].pos[0] - atoms[b].pos[0];
            const double y = atoms[a].pos[1] - atoms[b].pos[1];
            const double z = atoms[a].pos[2] - atoms[b].pos[2];
            const double distance = std::sqrt(x * x + y * y + z * z);
            if (distance < 1e-14)
                continue;
            const double inverse = 1.0 / distance;
            pairs_.push_back({a,
                              b,
                              distance,
                              inverse,
                              inverse * inverse * inverse,
                              becke_size_adjust(atoms[a].Z, atoms[b].Z, level),
                              {x, y, z}});
        }
    }
}

void internal::BeckeGrid::partition(GridPoint* points, std::size_t count) const
{
    const int natm = static_cast<int>(atoms_.size());
    const auto tiles = response_tiles(points, count);
    if (tiles.empty())
        return;
    const auto tile_work = [&](const GridTile& tile, GridBuffer& scratch) {
        double* xyz = scratch.data();
        double* dist = xyz + 3 * grid_tile;
        double* raw = dist + natm * grid_tile;
        for (std::size_t i = 0; i < tile.count; ++i)
        {
            xyz[i] = points[tile.start + i].x;
            xyz[grid_tile + i] = points[tile.start + i].y;
            xyz[2 * grid_tile + i] = points[tile.start + i].z;
        }
        for (int a = 0; a < natm; ++a)
        {
            point_lanes(tile.count, [&](std::size_t i, auto lanes) {
                using V = decltype(lanes)::Value;
                const auto x = lanes.load(xyz + i) - atoms_[a].pos[0];
                const auto y = lanes.load(xyz + grid_tile + i) - atoms_[a].pos[1];
                const auto z = lanes.load(xyz + 2 * grid_tile + i) - atoms_[a].pos[2];
                lanes.store(dist + a * grid_tile + i, sqrt(x * x + y * y + z * z));
                lanes.store(raw + a * grid_tile + i, V(1.0));
            });
        }
        for (const auto& pair : pairs_)
        {
            point_lanes(tile.count, [&](std::size_t i, auto lanes) {
                auto mu = (lanes.load(dist + pair.a * grid_tile + i) - lanes.load(dist + pair.b * grid_tile + i)) *
                          pair.inverse;
                mu += pair.adjustment * (1.0 - mu * mu);
                const auto s = 0.5 * becke_step(becke_step(becke_step(mu)));
                double* a = raw + pair.a * grid_tile + i;
                double* b = raw + pair.b * grid_tile + i;
                lanes.store(a, lanes.load(a) * (0.5 - s));
                lanes.store(b, lanes.load(b) * (0.5 + s));
            });
        }
        point_lanes(tile.count, [&](std::size_t i, auto lanes) {
            using V = decltype(lanes)::Value;
            V sum(0.0);
            for (int a = 0; a < natm; ++a)
                sum += lanes.load(raw + a * grid_tile + i);
            lanes.store(dist + i, 1.0 / sum);
        });
        for (std::size_t i = 0; i < tile.count; ++i)
        {
            auto& p = points[tile.start + i];
            p.weight = (p.volume * raw[tile.parent * grid_tile + i]) * dist[i];
        }
    };
#pragma omp parallel
    {
        GridBuffer scratch((2 * natm + 3) * grid_tile);
#pragma omp for schedule(static)
        for (const auto& tile : tiles)
            tile_work(tile, scratch);
    }
}

internal::BeckeGrid::AtomicTemplates internal::BeckeGrid::atomic_templates(int n_radial, int n_angular) const
{
    // gen_atomic_grids caches one template per element within each call.
    AtomicTemplates atomic;
    for (const auto& atom : atoms_)
    {
        auto& pts = atomic[atom.Z];
        if (pts.empty())
            pts = atomic_points(level_, atom.Z, n_radial, n_angular);
    }
    return atomic;
}

std::vector<GridPoint> internal::BeckeGrid::raw_points(int n_radial, int n_angular) const
{
    const auto atomic = atomic_templates(n_radial, n_angular);
    std::vector<std::size_t> offsets(atoms_.size() + 1);
    for (std::size_t a = 0; a < atoms_.size(); ++a)
        offsets[a + 1] = offsets[a] + atomic[atoms_[a].Z].size();
    std::vector<GridPoint> result(offsets.back());
#pragma omp parallel for schedule(static)
    for (std::size_t a = 0; a < atoms_.size(); ++a)
    {
        const auto& atom = atoms_[a];
        const auto& pts = atomic[atom.Z];
        for (std::size_t i = 0; i < pts.size(); ++i)
        {
            const auto& p = pts[i];
            result[offsets[a] + i] = {atom.pos[0] + p.x,   atom.pos[1] + p.y, atom.pos[2] + p.z, 0.0,
                                      static_cast<int>(a), p.volume};
        }
    }
    if (level_ == GridLevel::Fine)
    {
        partition(result.data(), result.size());
    }
    else
    {
        // SG0 / SG1: their pair orientation and arithmetic.
        std::vector<double> weights(atoms_.size());
        for (auto& p : result)
        {
            becke_raw_weights(atoms_.data(), static_cast<int>(atoms_.size()), p.x, p.y, p.z, weights.data(), level_);
            p.weight = p.volume * weights[p.parent_atom];
        }
    }
    return result;
}

namespace
{
// Coordinates are center positions relative to the moving point. Each
// Becke factor then has only six active variables, even in a large grid.
struct Radius
{
    double r;
    std::array<double, 3> normal;

    void evaluate(const native::Atom& atom, const GridPoint& point)
    {
        normal = {atom.pos[0] - point.x, atom.pos[1] - point.y, atom.pos[2] - point.z};
        r = std::sqrt(std::inner_product(normal.begin(), normal.end(), normal.begin(), 0.));
        const double inv = response_inverse(r);
        for (double& x : normal)
            x *= inv;
    }
};

struct Switch
{
    double value;
    std::array<double, 6> grad;
    std::array<std::array<double, 6>, 6> hess;

    void evaluate(const internal::BeckeGrid::Pair& pair, const Radius& a, const Radius& b)
    {
        const double inv = pair.inverse;
        const double mu = (a.r - b.r) * inv;
        const double adjust = pair.adjustment;
        value = mu + adjust * (1 - mu * mu);
        double first = 1 - 2 * adjust * mu;
        double second = -2 * adjust;
        for (int step = 0; step < 3; ++step)
        {
            const double slope = 1.5 * (1 - value * value);
            second = slope * second - 3 * value * first * first;
            first *= slope;
            value = becke_step(value);
        }
        value *= 0.5;
        first *= 0.5;
        second *= 0.5;
        // Differentiate R*mu = ra-rb twice.
        std::array<double, 6> dir{};
        std::array<double, 6> dmu{};
        for (int i = 0; i < 6; ++i)
        {
            const double sign = i < 3 ? 1. : -1.;
            dir[i] = sign * pair.delta[i % 3] * inv;
            dmu[i] = inv * (sign * (i < 3 ? a : b).normal[i % 3] - mu * dir[i]);
            grad[i] = first * dmu[i];
        }
        for (int i = 0; i < 6; ++i)
        {
            const auto& radius = i < 3 ? a : b;
            for (int j = 0; j < 6; ++j)
            {
                const bool same = i / 3 == j / 3;
                const double diagonal = i % 3 == j % 3 ? 1. : 0.;
                const double rr = inv * ((same ? diagonal : -diagonal) - dir[i] * dir[j]);
                const double dr = same ? (i < 3 ? 1. : -1.) * response_inverse(radius.r) *
                                             (diagonal - radius.normal[i % 3] * radius.normal[j % 3])
                                       : 0.;
                const double d2mu = inv * (dr - mu * rr - dir[i] * dmu[j] - dir[j] * dmu[i]);
                hess[i][j] = second * dmu[i] * dmu[j] + first * d2mu;
            }
        }
    }

    // Differentiate prefix * (1/2 + sign * value) before advancing the prefix.
    void multiply(const internal::BeckeGrid::Pair& pair, double sign, double suffix, double& prefix,
                  std::span<double> gradient, std::span<double> curvature) const
    {
        const int dim = static_cast<int>(gradient.size());
        const auto index = [&](int i) { return 3 * (i < 3 ? pair.a : pair.b) + i % 3; };
        for (int i = 0; i < 6; ++i)
        {
            const int x = index(i);
            const double factor = sign * suffix;
            for (int j = 0; j < 6; ++j)
                curvature[x * dim + index(j)] += factor * prefix * hess[i][j];
            for (int y = 0; y < dim; ++y)
            {
                const double cross = factor * grad[i] * gradient[y];
                curvature[x * dim + y] += cross;
                curvature[y * dim + x] += cross;
            }
        }
        const double s = 0.5 + sign * value;
        for (double& v : gradient)
            v *= s;
        for (int i = 0; i < 6; ++i)
            gradient[index(i)] += prefix * sign * grad[i];
        prefix *= s;
    }
};
} // namespace

void internal::BeckeGrid::accumulate_curvature(std::span<const GridPoint> points, const double* energy,
                                               const double* dw, double* hessian) const
{
    const int n = static_cast<int>(atoms_.size());
    const int dim = 3 * n;
    std::vector<Radius> radii(n);
    std::vector<Switch> switches(pairs_.size());
    std::vector<std::vector<std::size_t>> cells(n);
    for (std::size_t k = 0; k < pairs_.size(); ++k)
    {
        cells[pairs_[k].a].push_back(k);
        cells[pairs_[k].b].push_back(k);
    }
    std::vector<double> product(n);
    std::vector<double> suffix(n + 1);
    std::vector<double> gradient(dim);
    std::vector<double> sum_grad(dim);
    std::vector<double> curvature(static_cast<std::size_t>(dim) * dim);
    for (std::size_t g = 0; g < points.size(); ++g)
    {
        const auto& p = points[g];
        if (energy[g] == 0 || p.volume == 0)
            continue;
        for (int a = 0; a < n; ++a)
        {
            radii[a].evaluate(atoms_[a], p);
            product[a] = 1.;
        }
        for (std::size_t k = 0; k < pairs_.size(); ++k)
        {
            const auto& pair = pairs_[k];
            switches[k].evaluate(pair, radii[pair.a], radii[pair.b]);
            product[pair.a] *= 0.5 - switches[k].value;
            product[pair.b] *= 0.5 + switches[k].value;
        }
        const double sum = std::accumulate(product.begin(), product.end(), 0.);
        const double weight = product[p.parent_atom] / sum;
        std::ranges::fill(curvature, 0.);
        std::ranges::fill(sum_grad, 0.);
        for (int a = 0; a < n; ++a)
        {
            const auto& cell = cells[a];
            // Prefix and suffix products keep the derivatives valid at zero
            // factors. Contract d²P directly with d(weight)/dP in O(N³).
            const double scale = ((a == p.parent_atom ? 1. : 0.) - weight) * p.volume;
            suffix[cell.size()] = scale;
            for (auto i = cell.size(); i > 0; --i)
            {
                const auto k = cell[i - 1];
                suffix[i - 1] = suffix[i] * (0.5 + (pairs_[k].a == a ? -1. : 1.) * switches[k].value);
            }
            double prefix = 1;
            std::ranges::fill(gradient, 0.);
            for (std::size_t f = 0; f < cell.size(); ++f)
            {
                const auto k = cell[f];
                const auto& pair = pairs_[k];
                const auto& t = switches[k];
                const double sign = pair.a == a ? -1. : 1.;
                t.multiply(pair, sign, suffix[f + 1], prefix, gradient, curvature);
            }
            for (int i = 0; i < dim; ++i)
                sum_grad[i] += gradient[i];
        }
        // Pull back relative coordinates and differentiate w sum = volume P.
        std::array<double, 3> parent_grad{};
        for (int i = 0; i < dim; ++i)
        {
            if (i / 3 != p.parent_atom)
                parent_grad[i % 3] -= sum_grad[i];
        }
        std::ranges::copy(parent_grad, sum_grad.begin() + std::ptrdiff_t{3} * p.parent_atom);
        for (int i = 0; i < dim; ++i)
        {
            const int x = 3 * p.parent_atom + i % 3;
            for (int j = 0; j < dim; ++j)
            {
                const int y = 3 * p.parent_atom + j % 3;
                const double c = energy[g] / sum;
                hessian[i * dim + j] -= c * (dw[g * dim + i] * sum_grad[j] + sum_grad[i] * dw[g * dim + j]);
                if (i == x || j == y)
                    continue;
                const double z = c * curvature[i * dim + j];
                hessian[i * dim + j] += z;
                hessian[x * dim + j] -= z;
                hessian[i * dim + y] -= z;
                hessian[x * dim + y] += z;
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one tile loop over atom pairs, in vector lanes
void internal::BeckeGrid::response(const GridPoint* points, std::size_t count, double* dw,
                                   double* normalized_weights) const
{
    // 512-point SoA scratch is allocated once per worker and reused. Nothing
    // scales with the full molecular grid except the requested output itself.
    const int natm = static_cast<int>(atoms_.size());
    const auto tiles = response_tiles(points, count);
    if (tiles.empty())
        return;
    const std::size_t stride = std::min(count, grid_tile);
    const auto tile_work = [&](const GridTile& tile, GridBuffer& scratch) {
        const auto n = tile.count;
        double* xyz = scratch.data();
        double* dist = xyz + 3 * stride;
        double* norm = dist + natm * stride;
        double* raw = norm + std::size_t{3} * natm * stride;
        double* dp = raw + natm * stride;
        std::fill(dp, dp + std::size_t{3} * natm * natm * stride, 0.0);
        const auto DP = [&](int a, int b, int d, std::size_t i) { return dp + ((a * natm + b) * 3 + d) * stride + i; };
        for (std::size_t i = 0; i < n; ++i)
        {
            xyz[i] = points[tile.start + i].x;
            xyz[stride + i] = points[tile.start + i].y;
            xyz[2 * stride + i] = points[tile.start + i].z;
        }
        for (int a = 0; a < natm; ++a)
        {
            point_lanes(n, [&](std::size_t i, auto lanes) {
                using V = decltype(lanes)::Value;
                const auto x = atoms_[a].pos[0] - lanes.load(xyz + i);
                const auto y = atoms_[a].pos[1] - lanes.load(xyz + stride + i);
                const auto z = atoms_[a].pos[2] - lanes.load(xyz + 2 * stride + i);
                const auto r = sqrt(x * x + y * y + z * z);
                const auto inv = response_inverse(r);
                lanes.store(dist + a * stride + i, r);
                lanes.store(norm + (static_cast<std::size_t>(a) * 3) * stride + i, x * inv);
                lanes.store(norm + (a * 3 + 1) * stride + i, y * inv);
                lanes.store(norm + (a * 3 + 2) * stride + i, z * inv);
                lanes.store(raw + a * stride + i, V(1.0));
            });
        }
        for (const auto& pair : pairs_)
        {
            const int a = pair.a;
            const int b = pair.b;
            const int parent = tile.parent;
            point_lanes(n, [&](std::size_t i, auto lanes) {
                const auto dr = lanes.load(dist + a * stride + i) - lanes.load(dist + b * stride + i);
                const auto g = dr * pair.inverse;
                const auto adjusted = g + pair.adjustment * (1.0 - g * g);
                const auto gadj = 1.0 - 2.0 * pair.adjustment * g;
                const auto p1 = becke_step(adjusted);
                const auto p2 = becke_step(p1);
                const auto p3 = becke_step(p2);
                const auto t =
                    (27.0 / 8.0) * (1.0 - p2 * p2) * (1.0 - p1 * p1) * (1.0 - adjusted * adjusted) * (0.5 * gadj);
                const auto sa = 0.5 * (1.0 - p3);
                const auto sb = 0.5 * (1.0 + p3);
                lanes.store(raw + a * stride + i, lanes.load(raw + a * stride + i) * sa);
                lanes.store(raw + b * stride + i, lanes.load(raw + b * stride + i) * sb);
                const auto pa = -t * response_inverse(sa);
                const auto pb = t * response_inverse(sb);
                for (int d = 0; d < 3; ++d)
                {
                    const auto na = lanes.load(norm + (a * 3 + d) * stride + i);
                    const auto nb = lanes.load(norm + (b * 3 + d) * stride + i);
                    const auto da = pair.inverse * na - (pair.delta[d] * pair.inverse3) * dr;
                    const auto db = pair.inverse * nb - (-pair.delta[d] * pair.inverse3) * (-dr);
                    const auto dir_a = a == parent ? db : da;
                    const auto dir_b = b == parent ? da : db;
                    lanes.store(DP(a, a, d, i), lanes.load(DP(a, a, d, i)) + pa * dir_a);
                    lanes.store(DP(a, b, d, i), lanes.load(DP(a, b, d, i)) + pb * dir_a);
                    lanes.store(DP(b, b, d, i), lanes.load(DP(b, b, d, i)) - pb * dir_b);
                    lanes.store(DP(b, a, d, i), lanes.load(DP(b, a, d, i)) - pa * dir_b);
                    if (a != parent && b != parent)
                    {
                        const auto ua_ub = (na - nb) / pair.distance;
                        lanes.store(DP(parent, a, d, i), lanes.load(DP(parent, a, d, i)) - pa * ua_ub);
                        lanes.store(DP(parent, b, d, i), lanes.load(DP(parent, b, d, i)) - pb * ua_ub);
                    }
                }
            });
        }
        point_lanes(n, [&](std::size_t i, auto lanes) {
            using V = decltype(lanes)::Value;
            V sum(0.0);
            for (int b = 0; b < natm; ++b)
                sum += lanes.load(raw + b * stride + i);
            lanes.store(dist + i, 1.0 / sum);
        });
        if (normalized_weights)
        {
            for (std::size_t i = 0; i < n; ++i)
                normalized_weights[tile.start + i] = raw[tile.parent * stride + i] * dist[i];
        }
        for (int a = 0; a < natm; ++a)
        {
            for (int d = 0; d < 3; ++d)
            {
                point_lanes(n, [&](std::size_t i, auto lanes) {
                    using V = decltype(lanes)::Value;
                    V sum(0.0);
                    for (int b = 0; b < natm; ++b)
                        sum += lanes.load(DP(a, b, d, i)) * lanes.load(raw + b * stride + i);
                    const auto z = lanes.load(dist + i);
                    const auto p = lanes.load(raw + tile.parent * stride + i);
                    const auto value = (lanes.load(DP(a, tile.parent, d, i)) * p) * z - p * z * z * sum;
                    lanes.store(xyz + i, value);
                });
                for (std::size_t i = 0; i < n; ++i)
                {
                    dw[(tile.start + i) * natm * 3 + static_cast<std::size_t>(a) * 3 + d] =
                        xyz[i] * points[tile.start + i].volume;
                }
            }
        }
    };
    const std::size_t scratch_size = (3 + 5 * natm + 3 * natm * natm) * stride;
    // Avoid even a serialized OpenMP region on the existing scalar entry.
    if (tiles.size() == 1)
    {
        GridBuffer scratch(scratch_size);
        tile_work(tiles.front(), scratch);
    }
    else
    {
#pragma omp parallel
        {
            GridBuffer scratch(scratch_size);
#pragma omp for schedule(static)
            for (const auto& tile : tiles)
                tile_work(tile, scratch);
        }
    }
}

// ── Grid assembly (MolecularGrid constructor) ────────────────────────────
//
// `level` selects the radial scheme and the per-shell angular order; GridLevel::SG0 is a
// uniform-order Treutler-Ahlrichs grid.
MolecularGrid::MolecularGrid(const native::Atom* atoms, int natm, GridLevel level, int radial_points,
                             int angular_points)
    : n_radial(radial_count(level, natm > 0 ? atoms[0].Z : 1, radial_points)), n_angular(angular_points)
{
    if (level == GridLevel::Fine)
    {
        points = internal::BeckeGrid(atoms, natm, level).raw_points(radial_points, angular_points);
        points.erase(
            std::ranges::remove_if(points, [](const auto& p) { return !(std::abs(p.weight) > 1e-30); }).begin(),
            points.end());
        return;
    }

    std::vector<double> becke_w(natm);

    for (int a = 0; a < natm; ++a)
    {
        for (auto p : atomic_points(level, atoms[a].Z, radial_points, angular_points))
        {
            p.x += atoms[a].pos[0];
            p.y += atoms[a].pos[1];
            p.z += atoms[a].pos[2];
            p.parent_atom = a;
            // SG0 / SG1: their pair orientation and arithmetic.
            const double inverse_sum = becke_raw_weights(atoms, natm, p.x, p.y, p.z, becke_w.data(), level);
            p.weight = (p.volume * becke_w[a]) * inverse_sum;
            if (std::abs(p.weight) > 1e-30)
                points.push_back(p);
        }
    }
}

} // namespace ATV::cpu::scf
