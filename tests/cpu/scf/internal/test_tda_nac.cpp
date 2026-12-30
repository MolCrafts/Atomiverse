#include "atomiverse/cpu/scf/internal/tda_nac.h"
#include <gtest/gtest.h>

using ATV::cpu::scf::RealMatrix;
using namespace ATV::cpu::scf::internal;

TEST(TdaNac, CisOverlapIncludesBothSpinReplacements)
{
    const RealMatrix x = {{1., 0.}, {0., 1.}};
    const RealMatrix identity = xt::eye<double>(3);
    EXPECT_EQ(cis_overlap(identity, 1, x, x), x);
    // For one occupied orbital, O_ab = M00 Mab + Ma0 M0b.
    const RealMatrix m = {{0.8, 0.2, 0.1}, {-0.3, 0.7, 0.2}, {0.1, -0.2, 0.9}};
    const auto overlap = cis_overlap(m, 1, x, x);
    for (int a = 1; a < 3; ++a)
    {
        for (int b = 1; b < 3; ++b)
            EXPECT_NEAR(overlap(a - 1, b - 1), m(0, 0) * m(a, b) + m(a, 0) * m(0, b), 1e-14);
    }
    RealMatrix phase = m;
    phase(0, 1) *= -1;
    phase(1, 1) *= -1;
    phase(2, 1) *= -1;
    const RealMatrix flipped = {{-1., 0.}, {0., 1.}};
    EXPECT_EQ(cis_overlap(phase, 1, x, flipped), overlap);
}
TEST(TdaNac, CisOverlapRejectsSingularOccupiedBlock)
{
    const RealMatrix m = {{0., 1.}, {1., 0.}};
    const RealMatrix x = xt::eye<double>(1);
    EXPECT_THROW(cis_overlap(m, 1, x, x), std::runtime_error);
}
TEST(TdaNac, AlignedDifferenceTracksPermutedAndFlippedRoots)
{
    const RealMatrix m = {{0.1, -0.98}, {0.98, 0.1}};
    EXPECT_DOUBLE_EQ(aligned_difference(m, 0, 1), 0.2);
    EXPECT_DOUBLE_EQ(aligned_difference(m, 1, 0), -0.2);
}
TEST(TdaNac, AlignedDifferenceRejectsAmbiguity)
{
    const RealMatrix m = {{0.7, 0.7}, {0.7, -0.7}};
    EXPECT_THROW(aligned_difference(m, 0, 1), std::runtime_error);
}

TEST(TdaNac, MatchRootsRejectsDuplicateAndAmbiguousAssignments)
{
    const RealMatrix duplicate = {{.9, 0.}, {-.9, 0.}};
    const RealMatrix competing = {{.9, .9}, {.1, .2}};
    EXPECT_THROW(match_roots(duplicate, 2), std::runtime_error);
    EXPECT_THROW(match_roots(competing, 2), std::runtime_error);
    EXPECT_THROW(match_roots(RealMatrix({{.8, 0.}, {0., 1.}}), 2), std::runtime_error);
}
