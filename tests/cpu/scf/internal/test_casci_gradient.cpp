#include "atomiverse/cpu/scf/internal/casci_gradient.h"

#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf::internal;
using Matrix = xt::xtensor<double, 2>;

TEST(CasciGradient, CasciWeightIncludesOnlyReferenceResponseCrossTerms)
{
    const CasResponse response{Matrix{{2., 1.}, {1., .5}}, Matrix{{1., .5}, {.5, -1.}}};
    // 2 Q(01,01) = 2, Q(00,11) = -2 + 1/2. Reversing the ket gives Q(01,10) = 1.
    EXPECT_DOUBLE_EQ(casci_weight(response, 0, 1, 0, 1), 3.5);
    EXPECT_DOUBLE_EQ(casci_weight(response, 0, 1, 1, 0), 1.);
}

TEST(CasciGradient, CasciRotationsEliminatesBothOrientationsWithinEachOccupation)
{
    Matrix f = {{0., 2., 0., 0.}, {4., 0., 1., 0.}, {0., 3., 0., 0.}, {0., 0., 6., 0.}};
    // Denominators +2 and -2 in the occupied pair and -3 in the virtual pair.
    const auto z = casci_rotations(f, {-3., -1., 1., 4.}, 1, 2, 3);
    EXPECT_DOUBLE_EQ(z(0, 1), 1.);
    EXPECT_DOUBLE_EQ(z(1, 0), -2.);
    EXPECT_DOUBLE_EQ(z(3, 2), -2.);
    EXPECT_DOUBLE_EQ(z(2, 1), 0.);
    EXPECT_DOUBLE_EQ(f(0, 1), 0.);
    EXPECT_DOUBLE_EQ(f(1, 0), 0.);
    EXPECT_DOUBLE_EQ(f(3, 2), 0.);
    EXPECT_DOUBLE_EQ(f(2, 1), 3.);
}

TEST(CasciGradient, CasciRotationsLeavesZeroSourceUnchanged)
{
    Matrix f = {{2., 0., 0.}, {0., 1., 0.}, {0., 0., 0.}};
    const auto z = casci_rotations(f, {-2., -1., 1.}, 1, 2, 3);
    for (double value : z)
        EXPECT_DOUBLE_EQ(value, 0.);
    EXPECT_DOUBLE_EQ(f(0, 0), 2.);
}

TEST(CasciGradient, CasciRotationsRejectsDegenerateActiveBoundary)
{
    Matrix f = xt::zeros<double>({3, 3});
    EXPECT_THROW(casci_rotations(f, {-1., -1., 1.}, 1, 2, 3), std::invalid_argument);
    EXPECT_THROW(casci_rotations(f, {-1., 1., 1.}, 0, 1, 2), std::invalid_argument);
}
} // namespace
