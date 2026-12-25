/// @file cpu/scf/grid.cpp
/// @brief Molecular integration grid with radial and Lebedev quadrature and Becke cells.
/// Batched partition/response transplanted from PySCF 2.15.1 dft/gen_grid.py,
/// lib/dft/grid_basis.c VXCgen_grid, and grad/rks.py grids_response_becke.
/// Copyright 2014-2022 The PySCF Developers. Licensed under Apache-2.0.
/// http://www.apache.org/licenses/LICENSE-2.0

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
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace scf {

// ── Bragg-Slater atomic radii (Bohr) ────────────────────────────────────

/// @brief Bragg-Slater atomic radius for element Z, returned in Bohr.
///
/// Radii for Z = 1..86 (H through Rn). Values for Z = 1..36 match PySCF's
/// `pyscf.dft.radi.BRAGG_RADII` table (used by PySCF's default Mura-Knowles
/// radial grid). For Z = 37..86 we fall back to Slater (1964) crystal radii
/// converted from Angstrom.
///
/// PySCF's BRAGG_RADII is itself based on:
///   J.C. Slater, "Atomic Radii in Crystals", JCP 41, 3199 (1964),
///   DOI 10.1063/1.1725697.
/// But uses 0.35 A for H (Slater's non-bonded radius, not the 0.25 A covalent)
/// and Bondi-style radii for noble gases. Matching the PySCF table exactly
/// avoids systematic mHa-scale offsets in UKS/RKS total energies when
/// validating against PySCF references.
///
/// Throws std::invalid_argument for Z < 1 or Z > 86.
///
/// @param Z Atomic number (1 <= Z <= 86).
/// @return Bragg-Slater radius in Bohr.
double bragg_slater_radius(int Z) {
    static constexpr double kA2B = units::kAngstromInBohr;
    static constexpr int kMaxZ = 86;
    // clang-format off
    static constexpr double radii[kMaxZ + 1] = {
        0.00 * kA2B,  //  0  placeholder (unused)
        // ── Z = 1..36: match PySCF dft.radi.BRAGG_RADII exactly ─────────
        0.35 * kA2B,  //  1  H   [PySCF 0.35 A non-bonded; was Slater 0.25 A]
        1.40 * kA2B,  //  2  He  [PySCF noble-gas value]
        1.45 * kA2B,  //  3  Li
        1.05 * kA2B,  //  4  Be
        0.85 * kA2B,  //  5  B
        0.70 * kA2B,  //  6  C
        0.65 * kA2B,  //  7  N
        0.60 * kA2B,  //  8  O
        0.50 * kA2B,  //  9  F
        1.50 * kA2B,  // 10  Ne  [PySCF noble-gas value]
        1.80 * kA2B,  // 11  Na
        1.50 * kA2B,  // 12  Mg
        1.25 * kA2B,  // 13  Al
        1.10 * kA2B,  // 14  Si
        1.00 * kA2B,  // 15  P
        1.00 * kA2B,  // 16  S
        1.00 * kA2B,  // 17  Cl
        1.80 * kA2B,  // 18  Ar  [PySCF noble-gas value]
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
        1.90 * kA2B,  // 36  Kr  [PySCF noble-gas value]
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
    };
    // clang-format on
    if (Z < 1 || Z > kMaxZ) {
        throw std::invalid_argument(
            "bragg_slater_radius: unsupported element Z=" + std::to_string(Z)
            + ". Supported range: Z=1..86");
    }
    return radii[Z];
}

// ── Lebedev angular quadrature ──────────────────────────────────────────
//
// All angular grids come from the tabulated Lebedev-Laikov data in
// lebedev_data.h (orders 6, 50, 110, 194, 302, 590). The earlier
// in-source octahedral-generator code and the Gauss-Legendre x uniform-phi
// product grid that was used as a placeholder for "Lebedev-110" have
// been removed -- they produced wrong weight distributions for spherical
// harmonics. See the `MolecularGrid` constructor below for the dispatch.

// PySCF 2.15.1 dft/radi.py, _treutler_ahlrichs_xi (H through Rn).
static double treutler_ahlrichs_xi(int Z, GridLevel level) {
    static constexpr double xi[] = {
        1.0,  0.8,  0.9,  1.8,  1.4,  1.3, 1.1,  0.9, 0.9, 0.9, 0.9, 1.4, 1.3,
        1.3,  1.2,  1.1,  1.0,  1.0,  1.0, 1.5,  1.4, 1.3, 1.2, 1.2, 1.2, 1.2,
        1.2,  1.2,  1.1,  1.1,  1.1,  1.1, 1.0,  0.9, 0.9, 0.9, 0.9, 2.0, 1.7,
        1.5,  1.5,  1.35, 1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2, 1.2,
        1.15, 1.15, 1.15, 2.5,  2.2,  2.5, 1.5,  1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
        1.5,  1.5,  1.5,  1.5,  1.5,  1.5, 1.5,  1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
        1.5,  1.5,  1.5,  1.5,  1.5,  1.5, 1.5,  1.5, 1.5};
    static_assert(sizeof(xi) / sizeof(*xi) == 87);
    // The legacy uniform grid used an unscaled transform beyond Kr.
    return Z > 36 && level != GridLevel::MatchPySCF ? 1.0 : xi[Z];
}

// PySCF 2.15.1 data/radii.py, BRAGG. Entries not listed here use the same
// Angstrom values as the legacy table. Use PySCF's Bohr conversion
// because the absolute radius sets the pruning boundaries.
static double pyscf_bragg_radius(int Z) {
    constexpr double angstrom_in_bohr = 1.0 / 0.52917721092;
    switch (Z) {
    case 54:
    case 86:
        return 2.10 * angstrom_in_bohr;
    case 85:
        return 1.45 * angstrom_in_bohr;
    default:
        return (bragg_slater_radius(Z) / units::kAngstromInBohr)
               * angstrom_in_bohr;
    }
}

// ── Treutler-Ahlrichs (M4) radial quadrature ──────────────────────────
//
// Reference: O. Treutler and R. Ahlrichs, "Efficient molecular
// numerical integration schemes", J. Chem. Phys. 102, 346 (1995),
// DOI 10.1063/1.469408 -- specifically the "M4" mapping in eq. (10).
//
// PySCF's default radial scheme. Uses Gauss-Chebyshev points on
// (-1, 1) mapped to r ∈ (0, ∞) via:
//   r = -xi/ln(2) * (1+x)^0.6 * ln((1-x)/2)
// where xi is an atom-specific scaling factor (see treutler_ahlrichs_xi).
//
// The returned RadialPoint.w already includes the r² Jacobian, so the
// 3D-space integral of f(r) over the radial axis is sum_i w_i * f(r_i)
// after inserting the solid angle. MatchPySCF includes 4*pi here, in
// the same multiplication order as PySCF's gen_atomic_grids.
static std::vector<RadialPoint> radial_grid_treutler_ahlrichs(int n, int Z,
                                                              GridLevel level) {
    std::vector<RadialPoint> pts(n);
    double xi = treutler_ahlrichs_xi(Z, level);
    double ln2 = xi / std::log(2.0);
    double step = units::pi / (n + 1);

    // PySCF loops i=0..n-1 with x=cos((i+1)*step), then reverses
    // so the returned r is ascending. We do the same so r[0] is the
    // smallest radius.
    for (int i = 0; i < n; ++i) {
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
        const double dr = step * sin_angle * ln2 * pow_term
                          * (-0.6 / one_plus_x * log_term + 1.0 / one_minus_x);
        const double r2 = point.r * point.r;
        point.w = level == GridLevel::MatchPySCF ? (4.0 * units::pi * r2) * dr
                                                 : r2 * dr;
    }
    return pts;
}

// ── Mura-Knowles radial quadrature ─────────────────────────────────────
// Reference: Mura & Knowles, JCP 104, 9848 (1996), equation (5).
// Uses the log3 mapping: r = -R * ln(1 - x^3), x = (i+0.5)/n.
// Matches PySCF's default radial grid (dft.gen_grid.RADII_ADJUST = none).

std::vector<RadialPoint> radial_grid_mura_knowles(int n, double R_bragg) {
    std::vector<RadialPoint> pts(n);
    for (int i = 0; i < n; ++i) {
        double x = (i + 0.5) / n;
        double x3 = x * x * x;
        double r = -R_bragg * std::log(1.0 - x3);

        // dr/dx = R * 3x^2 / (1 - x^3)
        double dr_dx = R_bragg * 3.0 * x * x / (1.0 - x3);
        // Uniform weight: 1/n
        double w_quad = 1.0 / n;

        // Total weight = r^2 * dr/dx * w_quad (4pi from angular)
        pts[i].r = r;
        pts[i].w = r * r * dr_dx * w_quad;
    }
    return pts;
}

// ── Euler-Maclaurin radial quadrature (SG-1 parent grid) ────────────────
// Reference: Gill, Johnson & Pople, Chem. Phys. Lett. 209, 506 (1993),
// using the Murray-Handy-Laming Euler-Maclaurin mapping that the SG-1
// EML-(50,194) parent grid is built on (Mol. Phys. 78, 997 (1993)):
//   r_i = R * i^2 / (n + 1 - i)^2,        i = 1..n
//   dr/di = R * 2 i (n+1) / (n + 1 - i)^3
// The integration node weight is uniform (1) on the i-grid; the returned
// RadialPoint.w already folds in the r^2 Jacobian so the 3-space integral
// of f(r) is sum_i w_i * f(r_i) after the 4*pi * angular-weight factor.

std::vector<RadialPoint> radial_grid_euler_maclaurin(int n, double R) {
    std::vector<RadialPoint> pts(n);
    const double np1 = static_cast<double>(n + 1);
    for (int idx = 0; idx < n; ++idx) {
        const double i = static_cast<double>(idx + 1); // i = 1..n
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
// Audited against Becke, JCP 88, 2547 (1988). The switching function
//   s(mu) = 1/2 [1 - f(f(f(mu)))],  f(mu) = (3/2) mu - (1/2) mu^3
// iterated exactly k = 3 times is correct and unchanged.
//
// The atomic-size adjustment is grid-level dependent:
//   - GridLevel::SG0 / SG1 use the *original Becke 1988* heteronuclear
//     adjustment of the Domain basis: chi = R_A/R_B, u = (chi-1)/(chi+1),
//     a = u/(u^2-1), clamped to |a| <= 1/2. (Audited against the spec
//     formula -- no discrepancy; SG0 stays bit-for-bit identical.)
//   - GridLevel::MatchPySCF uses PySCF's default `treutler_atomic_radii_
//     adjust` (JCP 102, 346 (1995)): with rad = sqrt(BRAGG_RADII[Z]),
//     a_ij = (1/4)(rad_j/rad_i - rad_i/rad_j), clamped to |a| <= 1/2.
//     This is what PySCF's level=3 grid actually applies, so MatchPySCF
//     reproduces it exactly.
// In all cases the adjustment is nu = mu + a (1 - mu^2).

// Becke step function: f(μ) = 1.5μ - 0.5μ³ (one iteration).
template <class V>
V becke_step(V mu) {
    return (3.0 - mu * mu) * mu * 0.5;
}

// Both partition and response use the same level-dependent size adjustment.
static double becke_size_adjust(int Z_a, int Z_b, GridLevel level) {
    double a;
    if (level == GridLevel::MatchPySCF) {
        // PySCF treutler_atomic_radii_adjust.
        const double rad_a = std::sqrt(pyscf_bragg_radius(Z_a));
        const double rad_b = std::sqrt(pyscf_bragg_radius(Z_b));
        a = 0.25 * (rad_b * (1.0 / rad_a) - rad_a * (1.0 / rad_b));
    } else {
        // Original Becke-1988 heteronuclear adjustment.
        const double chi = bragg_slater_radius(Z_a) / bragg_slater_radius(Z_b);
        const double u = (chi - 1.0) / (chi + 1.0);
        a = u / (u * u - 1.0);
    }
    return std::max(-0.5, std::min(0.5, a));
}

// Becke cell weights at r. MatchPySCF returns the raw cell products and
// reciprocal sum separately to preserve VXCgen_grid's weight arithmetic.
// The legacy grids normalize in place and return 1.
static double becke_raw_weights(const native::Atom* atoms, int natm, double rx,
                                double ry, double rz, double* weights,
                                GridLevel level = GridLevel::SG0) {
    if (natm == 1) {
        weights[0] = 1.0;
        return 1.0;
    }

    // Compute distances from grid point to each atom
    std::vector<double> dist(natm);
    for (int a = 0; a < natm; ++a) {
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

    const bool match_pyscf = level == GridLevel::MatchPySCF;
    for (int a = 0; a < natm; ++a) {
        const int first = match_pyscf ? 0 : a + 1;
        const int last = match_pyscf ? a : natm;
        for (int b = first; b < last; ++b) {
            double dx = atoms[a].pos[0] - atoms[b].pos[0];
            double dy = atoms[a].pos[1] - atoms[b].pos[1];
            double dz = atoms[a].pos[2] - atoms[b].pos[2];
            double R_AB = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (R_AB < 1e-14)
                continue;

            // PySCF 2.15.1 lib/dft/grid_basis.c, VXCgen_grid.
            const double dr = dist[a] - dist[b];
            double mu = match_pyscf ? dr * (1.0 / R_AB) : dr / R_AB;
            mu += becke_size_adjust(atoms[a].Z, atoms[b].Z, level)
                  * (1.0 - mu * mu);
            if (match_pyscf) {
                const double s = 0.5 * becke_step(becke_step(becke_step(mu)));
                weights[a] *= 0.5 - s;
                weights[b] *= 0.5 + s;
            } else {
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
    if (!match_pyscf) {
        if (total > 1e-30)
            for (int a = 0; a < natm; ++a)
                weights[a] /= total;
        return 1.0;
    }
    return 1.0 / total;
}

// ── Angular-order dispatch ──────────────────────────────────────────────
//
// Resolve a requested Lebedev order to the tabulated grid pointer and its
// point count. Recognizes {6, 38, 50, 86, 110, 194, 266, 302, 350, 434,
// 590, 770}; non-tabulated values round DOWN to the next supported order.
static void resolve_lebedev_grid(int order, const lebedev::Point*& pts,
                                 int& n_pts) {
    if (order >= 770) {
        pts = lebedev::grid_770;
        n_pts = lebedev::n_770;
    } else if (order >= 590) {
        pts = lebedev::grid_590;
        n_pts = lebedev::n_590;
    } else if (order >= 434) {
        pts = lebedev::grid_434;
        n_pts = lebedev::n_434;
    } else if (order >= 350) {
        pts = lebedev::grid_350;
        n_pts = lebedev::n_350;
    } else if (order >= 302) {
        pts = lebedev::grid_302;
        n_pts = lebedev::n_302;
    } else if (order >= 266) {
        pts = lebedev::grid_266;
        n_pts = lebedev::n_266;
    } else if (order >= 194) {
        pts = lebedev::grid_194;
        n_pts = lebedev::n_194;
    } else if (order >= 110) {
        pts = lebedev::grid_110;
        n_pts = lebedev::n_110;
    } else if (order >= 86) {
        pts = lebedev::grid_86;
        n_pts = lebedev::n_86;
    } else if (order >= 50) {
        pts = lebedev::grid_50;
        n_pts = lebedev::n_50;
    } else if (order >= 38) {
        pts = lebedev::grid_38;
        n_pts = lebedev::n_38;
    } else {
        pts = lebedev::grid_6;
        n_pts = lebedev::n_6;
    }
}

// SG-1 pruning alpha-quadruple (Gill-Johnson-Pople 1993). The four entries
// are alpha_1..alpha_4: the radial fractions r/R that delimit the 5
// Lebedev regions {6, 38, 86, 194, 86}.
struct SG1Alpha {
    double a1, a2, a3, a4;
};

static SG1Alpha sg1_alpha(int Z) {
    if (Z <= 2)
        return {0.25, 0.5, 1.0, 4.5}; // H, He
    if (Z <= 10)
        return {0.1667, 0.5, 0.9, 3.5}; // Li-Ne
    return {0.1, 0.4, 0.8, 2.5};        // Na-Ar (and heavier)
}

// SG-1 atom-size radius: R = 1/2 * Bragg-Slater radius, EXCEPT hydrogen,
// which keeps the full Bragg-Slater radius (no 1/2 factor).
static double sg1_atom_radius(int Z) {
    double R = bragg_slater_radius(Z);
    return (Z == 1) ? R : 0.5 * R;
}

// ── lebedev_order_for_shell ─────────────────────────────────────────────

int lebedev_order_for_shell(GridLevel level, int Z, double r, double R,
                            int radial_index, int n_radial, int uniform_order) {
    if (level == GridLevel::SG0) {
        return uniform_order;
    }

    (void)radial_index;
    (void)n_radial;

    if (level == GridLevel::SG1) {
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

    // MatchPySCF: faithful port of PySCF's nwchem_prune for the level=3
    // grid (pyscf/dft/gen_grid.py).
    //
    //   leb_ngrid = LEBEDEV_NGRID[4:] = {38,50,74,86,110,146,170,194,
    //                                    230,266,302,350,434,590,770,...}
    //   leb_l     = [1, 3, idx-1, idx, idx-1]   (idx = index of n_ang)
    //   region    = sum(rads/r_atom > alphas[period])   in 0..4
    //   angs      = leb_ngrid[leb_l[region]]
    // with r_atom = BRAGG_RADII[Z] (full radius, no 1/2 factor, no
    // hydrogen exception), and the same SG-1 alpha quadruples.
    //
    // The level-3 maximum angular order n_ang comes from PySCF's
    // ANG_ORDER table (_default_ang): periods 1-2 (Z<=10) -> order 29 ->
    // 302 points; period 3 (Na-Ar) -> order 35 -> 434 points.
    //
    //   Z<=10  (periods 1-2): _default_ang lvl-3 -> order 29 -> n_ang=302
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

// PySCF 2.15.1 lib/dft/grid_basis.c, VXCgen_grid (Apache-2.0).
// Keep atom-pair and atom-reduction order; SIMD lanes are independent points.
namespace {
constexpr std::size_t grid_tile = 512;
using GridBuffer = std::vector<double, xsimd::aligned_allocator<double, 64>>;
using std::sqrt;

// PySCF 2.15.1 dft/gen_grid.py, RAD_GRIDS[3] / _default_rad.
int radial_count(GridLevel level, int z, int uniform_count) {
    if (level == GridLevel::SG0)
        return uniform_count;
    if (level == GridLevel::SG1)
        return 50;
    return z <= 2    ? 50
           : z <= 10 ? 75
           : z <= 18 ? 80
           : z <= 36 ? 90
           : z <= 54 ? 95
                     : 100;
}

std::vector<GridPoint> atomic_points(GridLevel level, int z, int n_radial,
                                     int n_angular) {
    const int nr = radial_count(level, z, n_radial);
    const double radius = level == GridLevel::SG1 ? sg1_atom_radius(z)
                          : level == GridLevel::MatchPySCF
                              ? pyscf_bragg_radius(z)
                              : bragg_slater_radius(z);
    const auto radial = level == GridLevel::SG1
                            ? radial_grid_euler_maclaurin(nr, radius)
                            : radial_grid_treutler_ahlrichs(nr, z, level);
    std::vector<GridPoint> points;
    points.reserve(nr * (level == GridLevel::MatchPySCF ? 434 : n_angular));
    for (int ir = 0; ir < nr; ++ir) {
        const auto& r = radial[ir];
        const int order =
            lebedev_order_for_shell(level, z, r.r, radius, ir, nr, n_angular);
        const lebedev::Point* angular;
        int na;
        resolve_lebedev_grid(order, angular, na);
        for (int ia = 0; ia < na; ++ia) {
            const auto& p = angular[ia];
            const double volume =
                (level == GridLevel::MatchPySCF ? r.w : 4.0 * units::pi * r.w)
                * p.w;
            points.push_back({r.r * p.x, r.r * p.y, r.r * p.z, 0.0, 0, volume});
        }
    }
    return points;
}

template <class V>
struct PointLanes {
    using Value = V;
    V load(const double* p) const {
        if constexpr (std::is_same_v<V, double>)
            return *p;
        else
            return V::load_unaligned(p);
    }
    void store(double* p, V v) const {
        if constexpr (std::is_same_v<V, double>)
            *p = v;
        else
            v.store_unaligned(p);
    }
};
template <class F>
void point_lanes(std::size_t count, F&& f) {
    using V = xsimd::batch<double>;
    std::size_t i = 0;
    for (; i + V::size <= count; i += V::size)
        f(i, PointLanes<V>{});
    for (; i < count; ++i)
        f(i, PointLanes<double>{});
}
template <class V>
V response_inverse(V x) {
    if constexpr (std::is_same_v<V, double>)
        return std::abs(x) > 1e-14 ? 1.0 / x : 0.0;
    else {
        const auto active = xsimd::abs(x) > V(1e-14);
        return xsimd::select(active, V(1.0) / xsimd::select(active, x, V(1.0)),
                             V(0.0));
    }
}

struct GridTile {
    std::size_t start, count;
    int parent;
};
// Response tiles never cross a parent boundary; they also support arbitrary
// caller subsets, including a single point and short final SIMD lanes.
std::vector<GridTile> response_tiles(const GridPoint* points,
                                     std::size_t count) {
    std::vector<GridTile> tiles;
    for (std::size_t start = 0; start < count;) {
        std::size_t stop = start + 1;
        while (stop < count && stop - start < grid_tile
               && points[stop].parent_atom == points[start].parent_atom)
            ++stop;
        tiles.push_back({start, stop - start, points[start].parent_atom});
        start = stop;
    }
    return tiles;
}
} // namespace

internal::BeckeGrid::BeckeGrid(const native::Atom* atoms, int natm,
                               GridLevel level)
    : level_(level) {
    if (natm < 0 || (natm && !atoms))
        throw std::invalid_argument("BeckeGrid: invalid atom array");
    if (natm)
        atoms_.assign(atoms, atoms + natm);
    pairs_.reserve(static_cast<std::size_t>(natm) * (natm > 0 ? natm - 1 : 0)
                   / 2);
    for (const auto& atom : atoms_)
        (void)bragg_slater_radius(atom.Z);
    // Legacy partition has a different pair orientation. Response always uses
    // the lower triangle, as in PySCF grad/rks.py.
    for (int a = 0; a < natm; ++a)
        for (int b = 0; b < a; ++b) {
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

void internal::BeckeGrid::partition(GridPoint* points,
                                    std::size_t count) const {
    const int natm = static_cast<int>(atoms_.size());
    const auto tiles = response_tiles(points, count);
    if (tiles.empty())
        return;
    const auto tile_work = [&](const GridTile& tile, GridBuffer& scratch) {
        double* xyz = scratch.data();
        double* dist = xyz + 3 * grid_tile;
        double* raw = dist + natm * grid_tile;
        for (std::size_t i = 0; i < tile.count; ++i) {
            xyz[i] = points[tile.start + i].x;
            xyz[grid_tile + i] = points[tile.start + i].y;
            xyz[2 * grid_tile + i] = points[tile.start + i].z;
        }
        for (int a = 0; a < natm; ++a)
            point_lanes(tile.count, [&](std::size_t i, auto lanes) {
                using V = typename decltype(lanes)::Value;
                const auto x = lanes.load(xyz + i) - atoms_[a].pos[0];
                const auto y =
                    lanes.load(xyz + grid_tile + i) - atoms_[a].pos[1];
                const auto z =
                    lanes.load(xyz + 2 * grid_tile + i) - atoms_[a].pos[2];
                lanes.store(dist + a * grid_tile + i,
                            sqrt(x * x + y * y + z * z));
                lanes.store(raw + a * grid_tile + i, V(1.0));
            });
        for (const auto& pair : pairs_)
            point_lanes(tile.count, [&](std::size_t i, auto lanes) {
                auto mu = (lanes.load(dist + pair.a * grid_tile + i)
                           - lanes.load(dist + pair.b * grid_tile + i))
                          * pair.inverse;
                mu += pair.adjustment * (1.0 - mu * mu);
                const auto s = 0.5 * becke_step(becke_step(becke_step(mu)));
                double* a = raw + pair.a * grid_tile + i;
                double* b = raw + pair.b * grid_tile + i;
                lanes.store(a, lanes.load(a) * (0.5 - s));
                lanes.store(b, lanes.load(b) * (0.5 + s));
            });
        point_lanes(tile.count, [&](std::size_t i, auto lanes) {
            using V = typename decltype(lanes)::Value;
            V sum(0.0);
            for (int a = 0; a < natm; ++a)
                sum += lanes.load(raw + a * grid_tile + i);
            lanes.store(dist + i, 1.0 / sum);
        });
        for (std::size_t i = 0; i < tile.count; ++i) {
            auto& p = points[tile.start + i];
            p.weight = (p.volume * raw[tile.parent * grid_tile + i]) * dist[i];
        }
    };
#pragma omp parallel
    {
        GridBuffer scratch((2 * natm + 3) * grid_tile);
#pragma omp for schedule(static)
        for (std::size_t t = 0; t < tiles.size(); ++t)
            tile_work(tiles[t], scratch);
    }
}

internal::BeckeGrid::AtomicTemplates
internal::BeckeGrid::atomic_templates(int n_radial, int n_angular) const {
    // gen_atomic_grids caches one template per element within each call.
    AtomicTemplates atomic;
    for (const auto& atom : atoms_) {
        auto& pts = atomic[atom.Z];
        if (pts.empty())
            pts = atomic_points(level_, atom.Z, n_radial, n_angular);
    }
    return atomic;
}

std::vector<GridPoint> internal::BeckeGrid::raw_points(int n_radial,
                                                       int n_angular) const {
    const auto atomic = atomic_templates(n_radial, n_angular);
    std::vector<std::size_t> offsets(atoms_.size() + 1);
    for (std::size_t a = 0; a < atoms_.size(); ++a)
        offsets[a + 1] = offsets[a] + atomic[atoms_[a].Z].size();
    std::vector<GridPoint> result(offsets.back());
#pragma omp parallel for schedule(static)
    for (std::size_t a = 0; a < atoms_.size(); ++a) {
        const auto& atom = atoms_[a];
        const auto& pts = atomic[atom.Z];
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const auto& p = pts[i];
            result[offsets[a] + i] = {atom.pos[0] + p.x,   atom.pos[1] + p.y,
                                      atom.pos[2] + p.z,   0.0,
                                      static_cast<int>(a), p.volume};
        }
    }
    if (level_ == GridLevel::MatchPySCF)
        partition(result.data(), result.size());
    else {
        // Preserve legacy pair orientation and division/reduction arithmetic.
        std::vector<double> weights(atoms_.size());
        for (auto& p : result) {
            becke_raw_weights(atoms_.data(), atoms_.size(), p.x, p.y, p.z,
                              weights.data(), level_);
            p.weight = p.volume * weights[p.parent_atom];
        }
    }
    return result;
}

void internal::BeckeGrid::response(const GridPoint* points, std::size_t count,
                                   double* dw,
                                   double* normalized_weights) const {
    // PySCF 2.15.1 grad/rks.py grids_response_becke/gen_grid_partition.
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
        double* raw = norm + 3 * natm * stride;
        double* dp = raw + natm * stride;
        std::fill(dp, dp + 3 * natm * natm * stride, 0.0);
        const auto DP = [&](int a, int b, int d, std::size_t i) {
            return dp + ((a * natm + b) * 3 + d) * stride + i;
        };
        for (std::size_t i = 0; i < n; ++i) {
            xyz[i] = points[tile.start + i].x;
            xyz[stride + i] = points[tile.start + i].y;
            xyz[2 * stride + i] = points[tile.start + i].z;
        }
        for (int a = 0; a < natm; ++a)
            point_lanes(n, [&](std::size_t i, auto lanes) {
                using V = typename decltype(lanes)::Value;
                const auto x = atoms_[a].pos[0] - lanes.load(xyz + i);
                const auto y = atoms_[a].pos[1] - lanes.load(xyz + stride + i);
                const auto z =
                    atoms_[a].pos[2] - lanes.load(xyz + 2 * stride + i);
                const auto r = sqrt(x * x + y * y + z * z);
                const auto inv = response_inverse(r);
                lanes.store(dist + a * stride + i, r);
                lanes.store(norm + (a * 3) * stride + i, x * inv);
                lanes.store(norm + (a * 3 + 1) * stride + i, y * inv);
                lanes.store(norm + (a * 3 + 2) * stride + i, z * inv);
                lanes.store(raw + a * stride + i, V(1.0));
            });
        for (const auto& pair : pairs_) {
            const int a = pair.a, b = pair.b, parent = tile.parent;
            point_lanes(n, [&](std::size_t i, auto lanes) {
                const auto dr = lanes.load(dist + a * stride + i)
                                - lanes.load(dist + b * stride + i);
                const auto g = dr * pair.inverse;
                const auto adjusted = g + pair.adjustment * (1.0 - g * g);
                const auto gadj = 1.0 - 2.0 * pair.adjustment * g;
                const auto p1 = becke_step(adjusted), p2 = becke_step(p1),
                           p3 = becke_step(p2);
                const auto t = (27.0 / 8.0) * (1.0 - p2 * p2) * (1.0 - p1 * p1)
                               * (1.0 - adjusted * adjusted) * (0.5 * gadj);
                const auto sa = 0.5 * (1.0 - p3), sb = 0.5 * (1.0 + p3);
                lanes.store(raw + a * stride + i,
                            lanes.load(raw + a * stride + i) * sa);
                lanes.store(raw + b * stride + i,
                            lanes.load(raw + b * stride + i) * sb);
                const auto pa = -t * response_inverse(sa),
                           pb = t * response_inverse(sb);
                for (int d = 0; d < 3; ++d) {
                    const auto na = lanes.load(norm + (a * 3 + d) * stride + i);
                    const auto nb = lanes.load(norm + (b * 3 + d) * stride + i);
                    const auto da = pair.inverse * na
                                    - (pair.delta[d] * pair.inverse3) * dr;
                    const auto db = pair.inverse * nb
                                    - (-pair.delta[d] * pair.inverse3) * (-dr);
                    const auto dir_a = a == parent ? db : da,
                               dir_b = b == parent ? da : db;
                    lanes.store(DP(a, a, d, i),
                                lanes.load(DP(a, a, d, i)) + pa * dir_a);
                    lanes.store(DP(a, b, d, i),
                                lanes.load(DP(a, b, d, i)) + pb * dir_a);
                    lanes.store(DP(b, b, d, i),
                                lanes.load(DP(b, b, d, i)) - pb * dir_b);
                    lanes.store(DP(b, a, d, i),
                                lanes.load(DP(b, a, d, i)) - pa * dir_b);
                    if (a != parent && b != parent) {
                        const auto ua_ub = (na - nb) / pair.distance;
                        lanes.store(DP(parent, a, d, i),
                                    lanes.load(DP(parent, a, d, i))
                                        - pa * ua_ub);
                        lanes.store(DP(parent, b, d, i),
                                    lanes.load(DP(parent, b, d, i))
                                        - pb * ua_ub);
                    }
                }
            });
        }
        point_lanes(n, [&](std::size_t i, auto lanes) {
            using V = typename decltype(lanes)::Value;
            V sum(0.0);
            for (int b = 0; b < natm; ++b)
                sum += lanes.load(raw + b * stride + i);
            lanes.store(dist + i, 1.0 / sum);
        });
        if (normalized_weights)
            for (std::size_t i = 0; i < n; ++i)
                normalized_weights[tile.start + i] =
                    raw[tile.parent * stride + i] * dist[i];
        for (int a = 0; a < natm; ++a)
            for (int d = 0; d < 3; ++d) {
                point_lanes(n, [&](std::size_t i, auto lanes) {
                    using V = typename decltype(lanes)::Value;
                    V sum(0.0);
                    for (int b = 0; b < natm; ++b)
                        sum += lanes.load(DP(a, b, d, i))
                               * lanes.load(raw + b * stride + i);
                    const auto z = lanes.load(dist + i),
                               p = lanes.load(raw + tile.parent * stride + i);
                    const auto value =
                        (lanes.load(DP(a, tile.parent, d, i)) * p) * z
                        - p * z * z * sum;
                    lanes.store(xyz + i, value);
                });
                for (std::size_t i = 0; i < n; ++i)
                    dw[(tile.start + i) * natm * 3 + a * 3 + d] =
                        xyz[i] * points[tile.start + i].volume;
            }
    };
    const std::size_t scratch_size = (3 + 5 * natm + 3 * natm * natm) * stride;
    // Avoid even a serialized OpenMP region on the existing scalar entry.
    if (tiles.size() == 1) {
        GridBuffer scratch(scratch_size);
        tile_work(tiles.front(), scratch);
    } else {
#pragma omp parallel
        {
            GridBuffer scratch(scratch_size);
#pragma omp for schedule(static)
            for (std::size_t t = 0; t < tiles.size(); ++t)
                tile_work(tiles[t], scratch);
        }
    }
}

// ── Grid assembly (MolecularGrid constructor) ────────────────────────────
//
// `level` selects the radial scheme and the per-shell angular order; for
// GridLevel::SG0 the legacy uniform-order Treutler-Ahlrichs path is
// reproduced verbatim.
MolecularGrid::MolecularGrid(const native::Atom* atoms, int natm,
                             GridLevel level, int n_radial, int n_angular) {

    this->n_radial = radial_count(level, natm > 0 ? atoms[0].Z : 1, n_radial);
    this->n_angular = n_angular;

    if (level == GridLevel::MatchPySCF) {
        points = internal::BeckeGrid(atoms, natm, level)
                     .raw_points(n_radial, n_angular);
        points.erase(std::remove_if(points.begin(), points.end(),
                                    [](const auto& p) {
                                        return !(std::abs(p.weight) > 1e-30);
                                    }),
                     points.end());
        return;
    }

    std::vector<double> becke_w(natm);

    for (int a = 0; a < natm; ++a) {
        for (auto p : atomic_points(level, atoms[a].Z, n_radial, n_angular)) {
            p.x += atoms[a].pos[0];
            p.y += atoms[a].pos[1];
            p.z += atoms[a].pos[2];
            p.parent_atom = a;
            // Legacy partition keeps its pair orientation and arithmetic.
            const double inverse_sum = becke_raw_weights(
                atoms, natm, p.x, p.y, p.z, becke_w.data(), level);
            p.weight = (p.volume * becke_w[a]) * inverse_sum;
            if (std::abs(p.weight) > 1e-30)
                points.push_back(p);
        }
    }
}

void becke_partition_weights_for_test(const native::Atom* atoms, int natm,
                                      double rx, double ry, double rz,
                                      double* weights) {
    const double inverse_sum =
        becke_raw_weights(atoms, natm, rx, ry, rz, weights);
    for (int a = 0; a < natm; ++a)
        weights[a] *= inverse_sum;
}

// ── Becke weight derivative (grid-response) ─────────────────────────────
//
// Verbatim port of PySCF's grids_response_becke / gen_grid_partition
// (pyscf/grad/rks.py) and get_smooth_function_derivative, restricted to the
// original_becke switching scheme.

double becke_weight_derivative(const native::Atom* atoms, int natm, double rx,
                               double ry, double rz, int parent,
                               GridLevel level, double* dw_out) {
    if (natm <= 1) {
        std::fill(dw_out, dw_out + 3 * natm, 0.0);
        return 1.0;
    }
    const GridPoint point{rx, ry, rz, 0.0, parent, 1.0};
    double weight = 1.0;
    internal::BeckeGrid(atoms, natm, level)
        .response(&point, 1, dw_out, &weight);
    return weight;
}

} // namespace scf
} // namespace cpu
} // namespace ATV
