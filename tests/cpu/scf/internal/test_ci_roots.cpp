#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;

TEST(CiRoots, DenseCiSolveOrdersExchangeSplitSpinStates)
{
    // Two singly occupied orbitals give J +/- K. The doubly occupied
    // singlets have a pair-transfer coupling K and energies U +/- K.
    const xt::xtensor<double, 2> h = xt::zeros<double>({2, 2});
    xt::xtensor<double, 4> g = xt::zeros<double>({2, 2, 2, 2});
    g(0, 0, 0, 0) = g(1, 1, 1, 1) = 3.;
    g(0, 0, 1, 1) = g(1, 1, 0, 0) = 1.;
    g(0, 1, 1, 0) = g(1, 0, 0, 1) = g(0, 1, 0, 1) = g(1, 0, 1, 0) = 0.25;
    internal::CiRoots roots;
    const auto sol = internal::dense_ci_solve(h, g, -2., 1, 1, nullptr, &roots, 4);
    ASSERT_EQ(roots.energies.size(), 4U);
    EXPECT_EQ(roots.multiplicities, (std::vector<int>{3, 1, 1, 1}));
    EXPECT_NEAR(roots.energies[0], -1.25, 1e-12);
    EXPECT_NEAR(roots.energies[1], -.75, 1e-12);
    EXPECT_NEAR(roots.energies[2], .75, 1e-12);
    EXPECT_NEAR(roots.energies[3], 1.25, 1e-12);
    EXPECT_EQ(sol.energy, roots.energies.front());
    EXPECT_NEAR(sol.c(1) * sol.c(2), -.5, 1e-12);

    // J - K is still the triplet when 2K is below the spin resolution window.
    constexpr double exchange = 4e-12;
    g(0, 1, 1, 0) = g(1, 0, 0, 1) = g(0, 1, 0, 1) = g(1, 0, 1, 0) = exchange;
    for (int count : {1, 2})
    {
        const auto ground = internal::dense_ci_solve(h, g, 0., 1, 1, nullptr, &roots, count);
        ASSERT_EQ(roots.energies.size(), static_cast<std::size_t>(count));
        EXPECT_EQ(roots.multiplicities, (count == 1 ? std::vector<int>{3} : std::vector<int>{3, 1}));
        EXPECT_NEAR(ground.c(1) * ground.c(2), -.5, 1e-12);
        EXPECT_EQ(ground.energy, roots.energies.front());
        EXPECT_NEAR(ground.energy, 1. - exchange, 1e-14);
        if (count == 2)
        {
            EXPECT_NEAR(roots.energies[1], 1. + exchange, 1e-14);
        }
    }
}

TEST(CiRoots, DenseCiSolveResolvesCompleteDegeneracyBeforeTruncation)
{
    // Four electrons in four orbitals, H proportional to identity.
    // D(Ms=0,1,2) = 36,16,1. Successive differences give 20 singlets,
    // 15 triplets and one quintet. Singlets and quintet share exchange parity.
    const xt::xtensor<double, 2> h = xt::zeros<double>({4, 4});
    const xt::xtensor<double, 4> g = xt::zeros<double>({4, 4, 4, 4});
    internal::CiRoots roots;
    for (int count : {1, 21, 36})
    {
        internal::dense_ci_solve(h, g, 2., 2, 2, nullptr, &roots, count);
        std::vector<int> expected(20, 1);
        expected.insert(expected.end(), 15, 3);
        expected.push_back(5);
        expected.resize(count);
        EXPECT_EQ(roots.multiplicities, expected);
        EXPECT_EQ(roots.energies, std::vector<double>(count, 2.));
    }
}
} // namespace
