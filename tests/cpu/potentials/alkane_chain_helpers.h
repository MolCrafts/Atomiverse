/// @file tests/cpu/potentials/alkane_chain_helpers.h
/// @brief All-trans united-atom alkane chain and its Dreiding-UA polyethylene
///        constants, shared by the bonded styles' closed-form tests
///        (test_bond_harmonic.cpp, test_angle_harmonic.cpp,
///        test_dihedral_multi_harmonic.cpp) and the special-bonds test of
///        test_pair_lj_cut.cpp.
///
/// LAMMPS bond_style harmonic and angle_style harmonic absorb the textbook
/// 1/2 factor: V = K (r - r0)^2 and V = K (theta - theta0)^2. The K values
/// below are already in that convention. Dihedral type "multi/harmonic"
/// stores V = sum_n=0..4 Cn cos^n(phi).
#pragma once

#include <cmath>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test
{
namespace potentials
{

inline constexpr double kKcalPerMolToEv = 1.0 / 23.060547830619026;

// CT-CT bond (alkane sp3-sp3 single bond).
inline constexpr double kAlkaneBondK_kcal = 268.0; // kcal/mol/Å^2 (LAMMPS K)
inline constexpr double kAlkaneBondR0 = 1.53;      // Å

// CT-CT-CT angle.
inline constexpr double kAlkaneAngleK_kcal = 60.0;                           // kcal/mol/rad^2 (LAMMPS K)
inline constexpr double kAlkaneAngleTheta0 = 109.5 * ATV::units::pi / 180.0; // rad

inline double alkane_bond_K_eV() { return kAlkaneBondK_kcal * kKcalPerMolToEv; }
inline double alkane_angle_K_eV() { return kAlkaneAngleK_kcal * kKcalPerMolToEv; }

/// CT-CT-CT-CT multi-harmonic coefficients (MSU paper, Tschopp 2010).
inline std::vector<double> alkane_dihedral_Cn_eV()
{
    return {
        1.73 * kKcalPerMolToEv,  // C0
        -4.49 * kKcalPerMolToEv, // C1
        0.776 * kKcalPerMolToEv, // C2
        6.99 * kKcalPerMolToEv,  // C3
        0.0,                     // C4
    };
}

/// @brief All-trans C_n united-atom chain in a planar zigzag.
///
/// Bond length b = kAlkaneBondR0; bond angle theta = kAlkaneAngleTheta0.
/// Carbons alternate y-positions with offset h = b * sin((π - theta) / 2).
/// x increments by p = b * cos((π - theta) / 2). The chain is laid along x
/// around the box centre to keep PBC images of the ends out of LJ range.
/// Every bond, angle and dihedral of the chain is added to the per-atom
/// topology, and the special list is built.
inline ATV::cpu::Frame make_all_trans_alkane(int n_carbons, double box_len)
{
    using namespace ATV;
    cpu::Frame frame(n_carbons);

    const double half_apex = (units::pi - kAlkaneAngleTheta0) / 2.0; // half of (180° - theta)
    const double dx_step = kAlkaneBondR0 * std::cos(half_apex);
    const double dy_step = kAlkaneBondR0 * std::sin(half_apex);

    const double x0 = (box_len - (n_carbons - 1) * dx_step) / 2.0;
    const double y0 = box_len / 2.0;
    const double z0 = box_len / 2.0;

    for (int i = 0; i < n_carbons; ++i)
    {
        frame.span(kAtom_x)[i] = x0 + i * dx_step;
        frame.span(kAtom_y)[i] = y0 + (i % 2 == 0 ? 0.0 : dy_step);
        frame.span(kAtom_z)[i] = z0;
        frame.span(kAtom_mass)[i] = 14.027; // CH2 united atom
        frame.span(kAtom_type)[i] = 0;
    }

    // The tag index must exist first so each helper can resolve the owner
    // atom's local row from its global tag.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int k = 0; k < n_carbons - 1; ++k)
        frame.add_bond(k, k + 1, 0);
    for (int k = 0; k < n_carbons - 2; ++k)
        frame.add_angle(k, k + 1, k + 2, 0);
    for (int k = 0; k < n_carbons - 3; ++k)
        frame.add_dihedral(k, k + 1, k + 2, k + 3, 0);
    frame.build_special_list();

    frame.box = cpu::Box::cubic(box_len);
    return frame;
}

} // namespace potentials
} // namespace atv_test
