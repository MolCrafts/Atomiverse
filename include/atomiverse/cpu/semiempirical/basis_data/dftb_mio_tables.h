/// @file cpu/semiempirical/basis_data/dftb_mio_tables.h
/// @brief Static multi-element SK parameter tables for SCC-DFTB2/3.
///
/// In-tree data only — nothing is parsed at build or run time (GPW
/// `gpw_tables.h` pattern). Element onsite / Hubbard U and pair **SK + repulsive** for H/C/N/O
/// are transcribed mio-1-1 (`dftb_mio_sk_tables.h`). DFTB2 (Elstner et al., Phys. Rev. B 58, 7260
/// (1998), DOI 10.1103/PhysRevB.58.7260) and DFTB3 (Gaus et al., J. Chem.
/// Theory Comput. 7, 931 (2011), DOI 10.1021/ct100684s). SK H⁰/S and repulsives match mio-1-1 for every ordered pair among
/// H/C/N/O. Hubbard derivatives \(U^{\mathrm{d}}\) and collinear spin
/// constants \(W\) are **not** in this table — they are explicit user input.
/// Unsupported Z throws at lookup.
///
/// Units in this header: energy [eV], length [Å], Hubbard U [eV], valence
/// electron count dimensionless.
#pragma once

#include <cstddef>

#include "atomiverse/core/unit_constants.h"

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace basis_data {

/// @brief One supported element's onsite + Hubbard data.
struct DftbElementRow {
    int z;            ///< atomic number
    const char* sym;  ///< element symbol
    int n_ao;         ///< basis size: 1 (s), 4 (sp) or 9 (spd)
    double n_val;     ///< valence electron count (Mulliken reference)
    double e_s;       ///< onsite s energy [eV]
    double e_p;       ///< onsite p energy [eV] (unused when n_ao==1)
    double hubbard_u; ///< Hubbard U [eV]
    double hubbard_p; ///< p-shell Hubbard U [eV], unused for H
    double r_cut;     ///< pair cutoff [Å]
    double e_d = 0.;  ///< onsite d energy [eV], used for spd only
};

// ── Element rows (H, C, N, O) ──────────────────────────────────────────
// Onsite energies and Hubbard U: transcribed mio-1-1 (Ha→eV) for **every**
// element here, not just H — e.g. C reads Es = −0.50489172 Ha and Us = 0.3647
// Ha straight from `C-C.skf`. Without orbital-resolved charges the s-shell U is
// used. The neutral s shell holds two electrons except on H (one).
inline constexpr DftbElementRow kDftbElements[] = {
    {1, "H", 1, 1.0, -6.492647642847, 0.000000000000, 11.415176530192, 0., 5.810366},
    {6, "C", 4, 4.0, -13.738803605321, -5.288671967091, 9.923992563912, 0.387425 * units::kHartreeInEv, 5.810366},
    {7, "N", 4, 5.0, -17.415287197432, -7.094769768916, 11.725386333396, 0.45642 * units::kHartreeInEv, 5.810366},
    {8, "O", 4, 6.0, -23.914249514572, -9.037763156895, 13.480520746262, 0.523305 * units::kHartreeInEv, 5.810366},
};

// Only readers with d-channel rotations can use these additional rows.
// P-P and S-S headers of mio-1-1 v1.1.0. The d shell starts empty.
inline constexpr DftbElementRow kMioSpdElements[] = {
    {15, "P", 9, 5., -.51063907 * units::kHartreeInEv, -.20276499 * units::kHartreeInEv,
     .2894 * units::kHartreeInEv, .2894 * units::kHartreeInEv, 13.36 * units::kBohrInAngstrom,
     .520437 * units::kHartreeInEv},
    {16, "S", 9, 6., -.6300087 * units::kHartreeInEv, -.25802653 * units::kHartreeInEv,
     .3288 * units::kHartreeInEv, .34432 * units::kHartreeInEv, 10.98 * units::kBohrInAngstrom,
     .02140766 * units::kHartreeInEv},
};
} // namespace basis_data
} // namespace semiempirical
} // namespace cpu
} // namespace ATV
