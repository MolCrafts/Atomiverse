/// @file tests/cpu/semiempirical/basis_data/test_dftb_spin_constants.cpp
/// @brief Unit tests of the published DFTB spin constants W
///        (cpu/semiempirical/basis_data/dftb_spin_constants.h).

#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"

using namespace ATV::cpu::semiempirical;

namespace
{

const basis_data::DftbSpinConstant* find_spin(const std::vector<basis_data::DftbSpinConstant>& table, int z)
{
    for (const auto& row : table)
    {
        if (row.z == z)
            return &row;
    }
    return nullptr;
}

} // namespace

TEST(DftbSpinConstants, PbeTableMatchesPublishedOxygenAndHydrogenRows)
{
    const auto* o = find_spin(basis_data::kDftbSpinConstantsPbeHa, 8);
    ASSERT_NE(o, nullptr);
    EXPECT_EQ(o->n_shell, 2);
    EXPECT_EQ(o->w_ha[1][1], -0.028);
    EXPECT_EQ(o->w_ha[0][1], -0.030);
    EXPECT_EQ(o->w_ha[1][0], -0.030);
    EXPECT_EQ(o->w_ha[0][0], -0.035);

    const auto* h = find_spin(basis_data::kDftbSpinConstantsPbeHa, 1);
    ASSERT_NE(h, nullptr);
    EXPECT_EQ(h->n_shell, 1);
    EXPECT_EQ(h->w_ha[0][0], -0.072);
}

TEST(DftbSpinConstants, LdaTableMatchesPublishedHydrogenRow)
{
    const auto* h = find_spin(basis_data::kDftbSpinConstantsLdaHa, 1);
    ASSERT_NE(h, nullptr);
    EXPECT_EQ(h->n_shell, 1);
    EXPECT_EQ(h->w_ha[0][0], -0.064);
}
