/// @file tests/cpu/scf/test_basis_set.cpp
/// @brief Unit tests of the free functions of cpu/scf/basis_set.h: the
///        display name of a `BasisSet` and the angular convention each set
///        is defined with.
///
/// def2 and Dunning sets are DEFINED with real spherical harmonics (5d/7f);
/// Pople sets stay Cartesian (6d by definition).

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/basis_table.h"
#include "atomiverse/cpu/scf/basis_set.h"

using namespace ATV;
using cpu::scf::angular_convention;
using cpu::scf::basis_set_name;
using cpu::scf::BasisSet;
using cpu::scf::basis_data::AngularConvention;

TEST(BasisSet, BasisSetNameNamesPople631pGsAndAugCcPVDZ) {
    EXPECT_STREQ(basis_set_name(BasisSet::Pople631pGs), "6-31+G*");
    EXPECT_STREQ(basis_set_name(BasisSet::AugCcPVDZ), "aug-cc-pVDZ");
}

/// The per-set convention gate.
TEST(BasisSet, AngularConventionSeparatesCartesianPopleFromSphericalSets) {
    EXPECT_EQ(angular_convention(BasisSet::STO3G),
              AngularConvention::Cartesian);
    EXPECT_EQ(angular_convention(BasisSet::Pople631G),
              AngularConvention::Cartesian);
    EXPECT_EQ(angular_convention(BasisSet::Pople631Gs),
              AngularConvention::Cartesian);
    EXPECT_EQ(angular_convention(BasisSet::Pople631pGs),
              AngularConvention::Cartesian);
    EXPECT_EQ(angular_convention(BasisSet::Def2SVP),
              AngularConvention::Spherical);
    EXPECT_EQ(angular_convention(BasisSet::Def2TZVP),
              AngularConvention::Spherical);
    EXPECT_EQ(angular_convention(BasisSet::AugCcPVDZ),
              AngularConvention::Spherical);
}
