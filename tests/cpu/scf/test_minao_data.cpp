#include "atomiverse/cpu/scf/minao_data.h"

#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::scf::minao;

TEST(MinaoData, ElementBasisContainsOccupiedNeutralShells) {
    for (int z = 1; z <= 9; ++z) {
        SCOPED_TRACE(z);
        ASSERT_TRUE(has_minao(z));
        const auto* basis = element_basis(z);
        ASSERT_NE(basis, nullptr);
        ASSERT_EQ(basis->n_shells, z < 5 ? 1 : 2);
        ASSERT_EQ(basis->n_ao, z <= 2 ? 1 : z <= 4 ? 2 : 5);
        for (int l = 0; l < basis->n_shells; ++l) {
            const auto& shell = basis->shells[l];
            EXPECT_EQ(shell.l, l);
            EXPECT_EQ(shell.n_contract, l == 0 && z > 2 ? 2 : 1);
            ASSERT_GT(shell.n_prim, 0);
            for (int i = 0; i < shell.n_prim; ++i) {
                EXPECT_GT(shell.alpha[i], 0);
                EXPECT_TRUE(std::isfinite(shell.alpha[i]));
                for (int j = 0; j < shell.n_contract; ++j)
                    EXPECT_TRUE(
                        std::isfinite(shell.coeff[i * shell.n_contract + j]));
            }
        }
        EXPECT_EQ(basis->occupations[0], z == 1 ? 1 : 2);
        if (z > 2)
            EXPECT_EQ(basis->occupations[1], z == 3 ? 1 : 2);
        for (int i = 2; i < basis->n_ao; ++i)
            EXPECT_NEAR(basis->occupations[i], (z - 4) / 3.0, 1e-12);
    }
}

TEST(MinaoData, ElementBasisReturnsNullOutsideTable) {
    for (int z : {-1, 0, 10, 11}) {
        EXPECT_EQ(element_basis(z), nullptr);
        EXPECT_FALSE(has_minao(z));
    }
}
} // namespace
