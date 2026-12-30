/// @file tests/cpu/vibration/test_supercell.cpp
/// @brief Unit tests of `cpu::vib::expand_supercell`
///        (cpu/vibration/supercell.h).

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/vibration/supercell.h"

using namespace ATV;
using namespace ATV::cpu::vib;

namespace
{

/// @brief 1-atom cubic cell (mass via Z=14).
cpu::Frame mono_cubic(double a)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 14;
    f.span(kAtom_mass)[0] = 28.085;
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(a);
    return f;
}

} // namespace

TEST(Supercell, ExpandSupercellReplicatesColumnsOfNonSymmetricCell)
{
    auto unit = mono_cubic(4.0);
    Mat3 h = Mat3::diagonal(4.0, 5.0, 6.0);
    h(0, 1) = 1.5;
    h(2, 0) = 0.8;
    unit.box.set_cell(h);
    auto sc = expand_supercell(unit, 2, 3, 1);
    ASSERT_EQ(sc.nlocal(), 6);
    EXPECT_FALSE(sc.has("atoms", kAtomPwSpecies.key));
    const auto& hs = sc.box.cell();
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_DOUBLE_EQ(hs(d, 0), 2 * h(d, 0));
        EXPECT_DOUBLE_EQ(hs(d, 1), 3 * h(d, 1));
        EXPECT_DOUBLE_EQ(hs(d, 2), h(d, 2));
    }
    // Enumeration order ia/ib/ic: atom 1 is b; atom 3 is a.
    EXPECT_DOUBLE_EQ(sc.span(kAtom_x)[1], 1.5);
    EXPECT_DOUBLE_EQ(sc.span(kAtom_y)[1], 5.0);
    EXPECT_DOUBLE_EQ(sc.span(kAtom_z)[1], 0.0);
    EXPECT_DOUBLE_EQ(sc.span(kAtom_x)[3], 4.0);
    EXPECT_DOUBLE_EQ(sc.span(kAtom_y)[3], 0.0);
    EXPECT_DOUBLE_EQ(sc.span(kAtom_z)[3], 0.8);
}

TEST(Supercell, ExpandSupercellPreservesProviderSlotsForEqualAtomicNumbers)
{
    cpu::Frame unit(2);
    unit.box = cpu::Box::cubic(4);
    unit.block("atoms").insert(kAtomPwSpecies.key,
                               cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    for (int i = 0; i < 2; ++i)
    {
        unit.span(kAtom_atomic_number)[i] = 14;
        unit.span(kAtomPwSpecies)[i] = 1 - i;
    }
    const auto sc = expand_supercell(unit, 2, 1, 3);
    ASSERT_TRUE(sc.has("atoms", kAtomPwSpecies.key));
    for (int row = 0; row < sc.nlocal(); ++row)
        EXPECT_EQ(sc.span(kAtomPwSpecies)[row], 1 - row % 2);
}

TEST(Supercell, ExpandSupercellAssignsConsecutiveTagsInImageAndBasisOrder)
{
    cpu::Frame unit(2);
    unit.block("atoms").insert(kAtomPwSpecies.key,
                               cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto h = Mat3::diagonal(4, 5, 6);
    h(0, 1) = 1.5;
    h(1, 2) = -0.5;
    unit.box.set_cell(h);
    for (int i = 0; i < 2; ++i)
    {
        unit.span(kAtom_tag)[i] = 37 - 30 * i;
        unit.span(kAtomPwSpecies)[i] = 1 - i;
        unit.span(kAtom_type)[i] = i + 1;
        unit.span(kAtom_atomic_number)[i] = 6 + 8 * i;
        unit.span(kAtom_mass)[i] = 12 + 16 * i;
        unit.span(kAtom_x)[i] = 0.5 * i;
        unit.span(kAtom_y)[i] = i;
        unit.span(kAtom_z)[i] = 2 * i;
    }
    const auto sc = expand_supercell(unit, 2, 3, 4);
    ASSERT_EQ(sc.nlocal(), 48);
    for (int d = 0; d < 3; ++d)
    {
        for (int k = 0; k < 3; ++k)
            EXPECT_DOUBLE_EQ(sc.box.cell()(k, d), h(k, d) * (d + 2));
    }
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            for (int c = 0; c < 4; ++c)
            {
                for (int i = 0; i < 2; ++i)
                {
                    const int row = ((a * 3 + b) * 4 + c) * 2 + i;
                    EXPECT_EQ(sc.span(kAtom_tag)[row], row + 1);
                    EXPECT_EQ(sc.span(kAtomPwSpecies)[row], 1 - i);
                    EXPECT_EQ(sc.span(kAtom_type)[row], i + 1);
                    EXPECT_EQ(sc.span(kAtom_atomic_number)[row], 6 + 8 * i);
                    EXPECT_EQ(sc.span(kAtom_mass)[row], 12 + 16 * i);
                    EXPECT_EQ(sc.span(kAtom_x)[row], 4 * a + 1.5 * b + 0.5 * i);
                    EXPECT_EQ(sc.span(kAtom_y)[row], 5 * b - 0.5 * c + i);
                    EXPECT_EQ(sc.span(kAtom_z)[row], 6 * c + 2 * i);
                }
            }
        }
    }
    EXPECT_EQ(unit.span(kAtom_tag)[0], 37);
    EXPECT_EQ(unit.span(kAtom_tag)[1], 7);
}
