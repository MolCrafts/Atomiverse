#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include <array>
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
TEST(Nevpt2Contractions, Nevpt2MatrixVanishesForFullActiveSpace)
{
    // With no external orbitals all eight projectors vanish, including transition terms.
    const xt::xtensor<double, 2> h = {{-1., 0.}, {0., 1.}};
    const xt::xtensor<double, 2> roots = {{1., 0., 0., 0.}, {0., 0., 0., 1.}};
    const CiSolution ci{-2., {1., 0., 0., 0.}, {1, 2}, {1, 2}};
    const auto identity = xt::eye<double>(2);
    const auto pt = internal::nevpt2_matrix(h, {}, ci, 0, 2, 0., identity, false, identity, roots, std::array{-2., 2.});
    EXPECT_EQ(pt, xt::zeros<double>({2, 2}));
}

TEST(Nevpt2Contractions, Nevpt2CorrectionGroupsSpinsAndRepeatedParticles)
{
    // Doubly occupied active level at -1, external level at +2.
    // Two singles of amplitude 0.3, one opposite-spin double of 0.2.
    xt::xtensor<double, 2> h = {{-1, 0.3}, {0.3, 2}};
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
            g(i, 1 - i, j, 1 - j) = 0.2;
    }
    CiSolution ci{-2, {1.0}, {1}, {1}};
    // For i = 0 each b stores (00,10,11) in triangular order.
    const std::array<double, 6> packed{0, 0, 0, 0, 0.2, 0};
    EXPECT_NEAR(internal::nevpt2_correction(h, packed, ci, 0, 1, 0, xt::eye<double>(2), true),
                -2 * 0.09 / 2.8 - 0.04 / 5.6, 1e-13);
    // Virtual Fock energy is 2 - (10|01).
    EXPECT_NEAR(internal::nevpt2_correction(h, g.storage(), ci, 0, 1, 0, xt::eye<double>(2)),
                -2 * 0.09 / 2.8 - 0.04 / 5.6, 1e-13);
}

TEST(Nevpt2Contractions, Nevpt2CorrectionUsesOneDyallGapPerSpatialPattern)
{
    // Sr puts one electron at +4. The other can remain at -1 (amplitude
    // 0.3) or move to +1 (amplitude 0.2), each in either spin channel.
    xt::xtensor<double, 2> h = {{-1, 0, 0.3}, {0, 1, 0}, {0.3, 0, 4}};
    xt::xtensor<double, 4> g = xt::zeros<double>({3, 3, 3, 3});
    for (int i : {0, 1})
    {
        for (int j : {0, 2})
            g(i, 1 - i, j, 2 - j) = g(j, 2 - j, i, 1 - i) = 0.2;
    }
    CiSolution ci{-2, {1., 0., 0., 0.}, {1, 2}, {1, 2}};
    constexpr double norm = 2 * (0.09 + 0.04);
    constexpr double moment = 2 * (5 * 0.09 + 7 * 0.04);
    EXPECT_NEAR(internal::nevpt2_correction(h, g.storage(), ci, 0, 2, 0, xt::eye<double>(3)), -norm * norm / moment,
                1e-13);
}

TEST(Nevpt2Contractions, Nevpt2CorrectionResolvesDegenerateVirtualsInAoOrder)
{
    // A roundoff-sized splitting selects 45-degree eigenvectors. In AO
    // order, the two Sr channels have distinct gaps of 5 and 7 Ha.
    xt::xtensor<double, 2> h = {{-1, 0, 0.3, 0}, {0, 1, 0, 0}, {0.3, 0, 4, 1e-13}, {0, 0, 1e-13, 4}};
    xt::xtensor<double, 4> g = xt::zeros<double>({4, 4, 4, 4});
    for (int i : {0, 1})
    {
        for (int j : {0, 3})
            g(i, 1 - i, j, 3 - j) = g(j, 3 - j, i, 1 - i) = 0.2;
    }
    CiSolution ci{-2, {1., 0., 0., 0.}, {1, 2}, {1, 2}};
    EXPECT_NEAR(internal::nevpt2_correction(h, g.storage(), ci, 0, 2, 0, xt::eye<double>(4)),
                -2 * (0.09 / 5 + 0.04 / 7), 1e-13);
}

TEST(Nevpt2Contractions, Nevpt2CorrectionIncludesCoreExchange)
{
    xt::xtensor<double, 2> h = xt::zeros<double>({5, 5});
    h(0, 0) = -3;
    h(1, 1) = -2;
    h(3, 3) = 1;
    h(4, 4) = 2;
    xt::xtensor<double, 4> g = xt::zeros<double>({5, 5, 5, 5});
    // Distinct core and virtual pairs with direct and exchanged couplings.
    for (int a : {3, 4})
    {
        int b = 7 - a;
        for (int i : {0, a})
        {
            for (int j : {1, b})
                g(i, a - i, j, 1 + b - j) = g(j, 1 + b - j, i, a - i) = a == 3 ? 0.3 : 0.1;
        }
    }
    CiSolution ci{-10, {1.0}, {0}, {0}};
    EXPECT_NEAR(internal::nevpt2_correction(h, g.storage(), ci, 2, 1, 0, xt::eye<double>(5)),
                -2 * (0.3 * 0.5 - 0.1 * 0.1) / 8, 1e-13);
}
TEST(Nevpt2Contractions, Nevpt2CorrectionCombinesThreeIndexSpinChannels)
{
    // Move a core and an active electron to distinct or repeated virtuals.
    xt::xtensor<double, 2> h = xt::zeros<double>({4, 4});
    h(0, 0) = -3;
    h(1, 1) = -1;
    h(2, 2) = 2;
    h(3, 3) = 4;
    xt::xtensor<double, 4> g = xt::zeros<double>({4, 4, 4, 4});
    for (int a : {2, 3})
    {
        for (int b : {2, 3})
        {
            for (int i : {0, a})
            {
                for (int j : {1, b})
                    g(i, a - i, j, 1 + b - j) = g(j, 1 + b - j, i, a - i) = a == b ? 0.2 : (a == 2 ? 0.3 : 0.1);
            }
        }
    }
    CiSolution ci{-8, {1.0}, {1}, {1}};
    EXPECT_NEAR(internal::nevpt2_correction(h, g.storage(), ci, 1, 1, 0, xt::eye<double>(4)),
                -2 * ((0.09 + 0.01 + 0.04) / 10 + 0.04 / 8 + 0.04 / 12), 1e-13);
}

TEST(Nevpt2Contractions, Nevpt2CorrectionIgnoresNullProjectors)
{
    xt::xtensor<double, 2> h = xt::zeros<double>({2, 2});
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    CiSolution ci{0, {1.0}, {1}, {1}};
    EXPECT_EQ(internal::nevpt2_correction(h, g.storage(), ci, 0, 1, 0, xt::eye<double>(2)), 0);
    EXPECT_EQ(internal::nevpt2_correction(h, g.storage(), ci, 0, 2, 0, xt::eye<double>(2)), 0);
}
} // namespace
