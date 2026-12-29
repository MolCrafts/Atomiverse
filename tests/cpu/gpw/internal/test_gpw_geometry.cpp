/// @file tests/cpu/gpw/internal/test_gpw_geometry.cpp
/// @brief Full all-electron spherical shell expansion and nuclear parameters.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"

using ATV::cpu::gpw::internal::GpwAtom;

// CP2K 2026.2 BASIS_SET, DZVP-ALLELECTRON alias DZVP-ALL, and POTENTIAL,
// ALLELECTRON alias ALL. H (41/1) gives 2s + 1p. C and O (621/41/1)
// give 3s + 2p + 1d, counting five real d harmonics.
TEST(GpwAtom, ConstructorExpandsAllElectronOrbitals)
{
    const double position[3] = {0.5, -0.25, 1};
    const GpwAtom hydrogen(position, molrs::Element::H);
    const GpwAtom carbon(position, molrs::Element::C);
    const GpwAtom oxygen(position, molrs::Element::O);
    ASSERT_EQ(hydrogen.basis.size(), 5u);
    ASSERT_EQ(carbon.basis.size(), 14u);
    ASSERT_EQ(oxygen.basis.size(), 14u);
    EXPECT_EQ(hydrogen.basis.front().size(), 4u);
    EXPECT_EQ(carbon.basis.front().size(), 6u);
    EXPECT_EQ(oxygen.basis.front().size(), 6u);
    EXPECT_DOUBLE_EQ(hydrogen.rloc, 0.2);
    EXPECT_DOUBLE_EQ(carbon.rloc, 0.34883045);
    EXPECT_DOUBLE_EQ(oxygen.rloc, 0.24762086);
    EXPECT_DOUBLE_EQ(hydrogen.z_val, 1);
    EXPECT_DOUBLE_EQ(carbon.z_val, 6);
    EXPECT_DOUBLE_EQ(oxygen.z_val, 8);
    EXPECT_DOUBLE_EQ(hydrogen.basis.front().at(0).alpha, 50.99918);
    EXPECT_DOUBLE_EQ(carbon.basis.front().at(0).alpha, 2808.064);
    EXPECT_DOUBLE_EQ(oxygen.basis.front().at(0).alpha, 5222.902);
    for (const auto* atom : {&hydrogen, &carbon, &oxygen})
    {
        EXPECT_TRUE(atom->cloc.empty());
        EXPECT_TRUE(atom->nonlocal.empty());
        ASSERT_EQ(atom->basis_l.size(), atom->basis.size());
        for (const auto& orbital : atom->basis)
        {
            for (const auto& primitive : orbital)
            {
                for (int axis = 0; axis < 3; ++axis)
                    EXPECT_DOUBLE_EQ(primitive.center[axis], position[axis]);
            }
        }
    }
}

TEST(GpwAtom, ConstructorRejectsUnavailableAllElectronBasis)
{
    const double origin[3] = {};
    EXPECT_THROW(GpwAtom(origin, molrs::Element::N), std::invalid_argument);
}
