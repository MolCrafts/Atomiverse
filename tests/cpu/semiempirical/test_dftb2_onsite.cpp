/// @file tests/cpu/semiempirical/test_dftb2_onsite.cpp
#include "../../../src/cpu/semiempirical/dftb2_onsite.h"
#include "atomiverse/core/unit_constants.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::semiempirical;
using ATV::cpu::linalg::RealMatrix;
using internal::dftb2::OnsiteBlocks;

// A single N atom. With K_sp=2 and K_pp=3 Ha the neutral populations
// are (2,1,1,1) and T_ij=K_ij B_ij off the diagonal.
class OnsiteBlocksFixture : public ::testing::Test
{
  protected:
    const std::array<int, 2> offsets{0, 4};
    OnsiteBlocks blocks;
    internal::ChargeMixer mixer{0.3, 6};
    std::array<double, 1> dq{};
    RealMatrix density = RealMatrix::from_shape({4, 4});
    RealMatrix overlap = RealMatrix::from_shape({4, 4});

    void SetUp() override
    {
        const DftbOnsiteIntegral nitrogen{7, {0, 1, 1, 1}, {0, 1, 1, 2}};
        blocks.prepare(std::array{7}, std::span{&nitrogen, 1});
        blocks.seed(dq, mixer, 0.3);
        density.fill(0.);
        overlap.fill(0.);
        for (int i = 0; i < 4; ++i)
        {
            density(i, i) = i == 0 ? 2. : 1.;
            overlap(i, i) = 1.;
        }
    }
};

TEST_F(OnsiteBlocksFixture, PopulationsDetectsCoherenceWithUnchangedTrace)
{
    // PS_sp = 1/2, SP_sp = 1/4, so the symmetrized population is 3/8.
    overlap(0, 1) = overlap(1, 0) = 0.25;
    EXPECT_DOUBLE_EQ(blocks.populations(density, overlap, offsets), 0.375);
    blocks.update(dq, nullptr);
    EXPECT_DOUBLE_EQ(dq[0], 0.);
}

TEST_F(OnsiteBlocksFixture, EnergyRemovesSphericalShell)
{
    density(1, 1) = density(2, 2) = density(3, 3) = 1.25;
    blocks.populations(density, overlap, offsets);
    blocks.update(dq, nullptr);
    EXPECT_DOUBLE_EQ(dq[0], 0.75);
    EXPECT_DOUBLE_EQ(blocks.energy(), 0.);
}

TEST_F(OnsiteBlocksFixture, EnergyCountsBothOffDiagonalEntries)
{
    // p deviations (+1/2,0,-1/2) give 3/4 Ha. The sp and pp
    // coherences add 2*(1/4)^2 + 3*(1/2)^2 Ha.
    density(1, 1) = 1.5;
    density(3, 3) = 0.5;
    density(0, 2) = density(2, 0) = 0.25;
    density(1, 2) = density(2, 1) = 0.5;
    blocks.populations(density, overlap, offsets);
    blocks.update(dq, nullptr);
    EXPECT_NEAR(blocks.energy(), 1.625 * ATV::units::kHartreeInEv, 1e-12);
}

TEST_F(OnsiteBlocksFixture, AddShiftContractsBothEndpoints)
{
    density(0, 1) = density(1, 0) = 0.25;
    blocks.populations(density, overlap, offsets);
    blocks.update(dq, nullptr);
    auto target = overlap;
    target.fill(0.);
    blocks.add_shift(overlap, offsets, 0.5, target);
    const double t = 0.5 * ATV::units::kHartreeInEv;
    EXPECT_DOUBLE_EQ(target(0, 1), t);
    EXPECT_DOUBLE_EQ(target(1, 0), t);
    // Per spin -{T,P}/4 has sp = -3T_sp/4 and ss = -T_sp/8.
    target.fill(0.);
    blocks.add_shift(density, offsets, -0.25, target);
    EXPECT_DOUBLE_EQ(target(0, 1), -0.75 * t);
    EXPECT_DOUBLE_EQ(target(0, 0), -t / 8);
}

TEST(DFTB2, SetOnsiteCorrectionKeepsTableOnMove)
{
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_onsite_correction(std::vector<DftbOnsiteIntegral>{{1, {0}, {0}}});
    DFTB2 moved{std::move(model)};
    ASSERT_TRUE(moved.onsite_correction());
    EXPECT_EQ(moved.onsite_correction()->at(0).z, 1);
    EXPECT_FALSE(moved.provides_system_stress());
    moved.set_onsite_correction(std::nullopt);
    EXPECT_TRUE(moved.provides_system_stress());
}
} // namespace
