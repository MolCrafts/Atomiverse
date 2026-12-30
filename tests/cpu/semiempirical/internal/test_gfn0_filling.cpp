#include "atomiverse/cpu/semiempirical/internal/gfn0_filling.h"

#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>

using ATV::cpu::semiempirical::internal::Gfn0Filling;

TEST(Gfn0Filling, OccupationConservesElectronsAndSpin)
{
    const auto check = [](int electrons, int singles, std::initializer_list<int> expected) {
        const Gfn0Filling filling(electrons, singles, static_cast<int>(expected.size()));
        int orbital = 0;
        int total = 0;
        int unpaired = 0;
        for (const int weight : expected)
        {
            const int f = filling.occupation(orbital++);
            EXPECT_EQ(f, weight);
            total += f;
            unpaired += static_cast<int>(f == 1);
        }
        EXPECT_EQ(total, electrons);
        EXPECT_EQ(unpaired, singles);
        EXPECT_EQ(filling.occupied() - filling.pairs(), singles);
        EXPECT_EQ(filling.occupied() + filling.pairs(), electrons);
    };
    // xTB 6.8.0 xtbout.json "fractional occupation" for the neutral CH3 and
    // CH2 geometries in TestGFN0.test_open_shell, --gfn 0 --etemp 0 --acc 1.0 --uhf 1 and 2.
    check(7, 1, {2, 2, 2, 1, 0, 0, 0, 0, 0, 0});
    check(6, 2, {2, 2, 1, 1, 0, 0, 0, 0});
    // Pauli filling at the paired, fully polarized and full alpha limits.
    check(4, 0, {2, 2, 0});
    check(2, 2, {1, 1, 0});
    check(5, 1, {2, 2, 1});
}

TEST(Gfn0Filling, ConstructorRejectsIncompatiblePopulations)
{
    EXPECT_THROW(Gfn0Filling(0, 0, 1), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(-2, 0, 2), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(3, 0, 2), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(2, 1, 2), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(1, 3, 3), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(4, 2, 2), std::runtime_error);
    EXPECT_THROW(Gfn0Filling(1, -1, 1), std::invalid_argument);
    EXPECT_THROW(Gfn0Filling(std::numeric_limits<int>::max(), 1, 8), std::runtime_error);
}
