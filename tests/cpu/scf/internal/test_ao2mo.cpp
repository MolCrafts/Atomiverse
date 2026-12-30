#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::scf
{
TEST(Ao2mo, Ao2moPackedRestoresBothOrientations)
{
    // With identity coefficients packed entry (10|00) gives four equal
    // permutations. (10|10) and (11|00) must remain distinct.
    const xt::xtensor<double, 2> pairs = {{1, 2, 3}, {2, 4, 5}, {3, 5, 6}};
    const xt::xtensor<double, 2> c = {{1, 0}, {0, 1}};
    const auto w = internal::ao2mo_packed(pairs, c, c, c, c);
    EXPECT_EQ(w(1, 0, 0, 0), 2.);
    EXPECT_EQ(w(0, 1, 0, 0), 2.);
    EXPECT_EQ(w(0, 0, 1, 0), 2.);
    EXPECT_EQ(w(0, 0, 0, 1), 2.);
    EXPECT_EQ(w(1, 0, 1, 0), 4.);
    EXPECT_EQ(w(1, 1, 0, 0), 3.);
    EXPECT_THROW(internal::ao2mo_packed(c, c, c, c, c), std::invalid_argument);
}

TEST(Ao2mo, PackedMixedBasisKeepsTheOrbitalPairFirst)
{
    // One orbital AO and two combined AOs. The packed column is (00,10,11).
    const xt::xtensor<double, 2> pairs = {{2.}, {3.}, {5.}};
    const xt::xtensor<double, 2> c = {{1.}};
    const xt::xtensor<double, 2> full = {{1., 0.}, {0., 1.}};
    const xt::xtensor<double, 2> occ = {{1.}, {0.}};
    const auto w = internal::ao2mo_packed(pairs, occ, full, c, c);
    ASSERT_EQ(w.shape(), (std::array<std::size_t, 4>{1, 1, 1, 2}));
    EXPECT_EQ(w(0, 0, 0, 0), 2.);
    EXPECT_EQ(w(0, 0, 0, 1), 3.);
}

TEST(Ao2mo, Ao2moOvovPreservesIndexOrderForUnequalBlocks)
{
    // One asymmetric AO entry makes the transform an outer product of
    // four distinct coefficient rows, with no symmetry to mask a swap.
    xt::xtensor<double, 4> eri = xt::zeros<double>({5, 5, 5, 5});
    eri(3, 0, 4, 2) = 2;
    const xt::xtensor<double, 2> c = {
        {1, 2, 3, 4, 5}, {2, 1, 0, 3, 4}, {3, 2, 1, 0, 4}, {4, 3, 2, 1, 0}, {5, 4, 3, 2, 1}};
    const auto g = ao2mo_ovov(eri, c, 2, 5);
    ASSERT_EQ(g.shape(), (std::array<std::size_t, 4>{2, 3, 2, 3}));
    for (int i = 0; i < 2; ++i)
    {
        for (int a = 0; a < 3; ++a)
        {
            for (int j = 0; j < 2; ++j)
            {
                for (int b = 0; b < 3; ++b)
                    EXPECT_EQ(g(i, a, j, b), 2 * c(3, i) * c(0, a + 2) * c(4, j) * c(2, b + 2));
            }
        }
    }
}
} // namespace ATV::cpu::scf
