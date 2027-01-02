#include "../../../src/cpu/semiempirical/gfn1_predictor.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::semiempirical::internal;

struct Gfn1Predictor : ::testing::Test
{
    Gfn1System sys;
    ATV::cpu::semiempirical::internal::Gfn1Predictor predictor;

    void SetUp() override
    {
        sys.n_at = 4;
        sys.n_ao = 8;
        sys.sh.resize(4);
        sys.atom_sh0 = {0, 1, 2, 3, 4};
        sys.S = xt::eye<double>(8);
        for (int i = 0; i < 4; ++i)
            sys.sh[i].ao0 = 2 * i;
        predictor.resize(8);
    }
};

TEST_F(Gfn1Predictor, StartKeepsOverlappingAtomsTogether)
{
    sys.S(7, 0) = sys.S(0, 7) = 0.2;
    predictor.start(sys, 100);
    EXPECT_FALSE(predictor.active());
}

TEST_F(Gfn1Predictor, StartUsesAllShellsOfEachAtom)
{
    sys.n_at = 2;
    sys.atom_sh0 = {0, 3, 5};
    sys.sh.resize(5);
    sys.sh[1].ao0 = 1;
    sys.sh[2].ao0 = 2;
    sys.sh[3].ao0 = 4;
    sys.sh[4].ao0 = 5;
    sys.S(3, 7) = sys.S(7, 3) = 0.08;
    predictor.start(sys, 100);
    EXPECT_TRUE(predictor.active());
    sys.S(3, 6) = sys.S(6, 3) = 0.08;
    predictor.start(sys, 100);
    EXPECT_FALSE(predictor.active());
}

TEST_F(Gfn1Predictor, AdvanceReservesFullStepsAndStopsOnSmallResidual)
{
    predictor.start(sys, 4);
    ASSERT_TRUE(predictor.active());
    predictor.advance(1.);
    EXPECT_TRUE(predictor.active());
    predictor.advance(1.);
    EXPECT_FALSE(predictor.active());
    predictor.start(sys, 4);
    predictor.advance(0.);
    EXPECT_FALSE(predictor.active());
}

TEST_F(Gfn1Predictor, DensityFillsInterleavedBlocksGlobally)
{
    predictor.start(sys, 100);
    ASSERT_TRUE(predictor.active());
    auto h = sys.S;
    auto p = sys.S;
    auto scratch = sys.S;
    h(0, 0) = h(1, 1) = -2;
    h(0, 1) = h(1, 0) = -1;
    h(6, 6) = -4;
    h(3, 3) = -1.5;
    ATV::cpu::linalg::RealVector energies = xt::zeros<double>({8});
    Gfn1Filling filling(8, 2, 0, 1);
    predictor.density(sys.S, h, energies, filling, p, scratch);
    for (int i = 0; i < 8; ++i)
    {
        for (int j = 0; j < 8; ++j)
        {
            double expected = i < 2 && j < 2 ? 1. : 0.;
            if (i == j && i == 3)
                expected = 1.;
            if (i == j && i == 6)
                expected = 2.;
            EXPECT_NEAR(p(i, j), expected, 1e-14);
        }
    }
}
TEST_F(Gfn1Predictor, DensitySharesDegenerateLevelsAcrossBlocksAtFixedSpin)
{
    predictor.start(sys, 100);
    ASSERT_TRUE(predictor.active());
    auto h = sys.S;
    auto p = sys.S;
    auto scratch = sys.S;
    ATV::cpu::linalg::RealVector energies = xt::zeros<double>({8});
    Gfn1Filling filling(8, 2, 300, 2);
    predictor.density(sys.S, h, energies, filling, p, scratch);
    for (int i = 0; i < 8; ++i)
        EXPECT_NEAR(p(i, i), 0.75, 1e-13);
    EXPECT_NEAR(filling.entropy(), 8 * (std::log(2.) - 0.25 * std::log(0.25) - 0.75 * std::log(0.75)), 1e-12);
}
} // namespace
