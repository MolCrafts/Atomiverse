#include "atomiverse/cpu/potentials/bond_morse.h"
#include "force_determinism_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>

using namespace ATV;

namespace {
class BondMorse : public testing::Test {
  protected:
    cpu::Frame f{3};
    cpu::Context ctx;
    cpu::BondMorse bond{{2, 3}, {std::log(2.), std::log(2.)}, {2, 2}};

    void SetUp() override {
        f.box = cpu::Box::cubic(16);
        f.rebuild_tag_index(0, 3);
        f.add_bond(0, 1, 0);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        bond.build({ctx, f});
    }
    void TearDown() override { bond.destroy({ctx, f}); }
};

TEST_F(BondMorse, ProfileCategoryReportsBond) {
    EXPECT_EQ(bond.profile_category(), ProfileCategory::bond);
}

TEST_F(BondMorse, RespaTermUsesBondLevel) {
    EXPECT_EQ(bond.respa_term(), md::RespaTerm::bond);
}

TEST_F(BondMorse, TrialInvariantAllowsRepeatedEvaluation) {
    EXPECT_TRUE(bond.trial_invariant());
}

TEST_F(BondMorse, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(cpu::BondMorse({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondMorse({1}, {1, 2}, {1}), std::invalid_argument);
    for (double bad : {0., -1., std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(cpu::BondMorse({bad}, {1}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondMorse({1}, {bad}, {1}), std::invalid_argument);
        EXPECT_THROW(cpu::BondMorse({1}, {1}, {bad}), std::invalid_argument);
    }
}

TEST_F(BondMorse, LaunchImagesObliqueBondAndHonoursIndependentRequests) {
    // Minimum image (1,-2,2) has r=3, q=1/2.
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_y)[0] = 14;
    f.span(kAtom_z)[0] = 2;
    const double scale = -std::log(2.) / 3;
    const double products[] = {1, 4, 4, -2, 2, -4};
    for (bool forces : {false, true})
        for (bool stress : {false, true}) {
            f.meta.get(kStress).fill(0);
            f.meta.get(kEnergy) = 1;
            f.meta.get(kEnergyBond) = 2;
            for (int i = 0; i < 2; ++i)
                f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] =
                    f.span(kAtom_fz)[i] = 0;
            bond.launch({ctx, f, 0, 0, forces, stress});
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1.5);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 2.5);
            for (int i = 0; i < 2; ++i) {
                const double fx = forces ? (i ? -scale : scale) : 0;
                EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[i], fx);
                EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[i], -2 * fx);
                EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[i], 2 * fx);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_DOUBLE_EQ(f.meta.get(kStress)[k],
                                 stress ? scale * products[k] : 0);
        }
}

TEST_F(BondMorse, LaunchRetainsOverlapEnergyAndVanishesAtEquilibrium) {
    for (int r : {2, 0}) {
        f.span(kAtom_x)[1] = r;
        bond.launch({ctx, f, 0, 0});
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), r ? 0 : 18);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        for (double v : f.meta.get(kStress))
            EXPECT_EQ(v, 0);
    }
}

TEST_F(BondMorse, LaunchRefreshesMixedTopologyWithSharedEndpoint) {
    f.span(kAtom_x)[1] = 2;
    bond.launch({ctx, f, 0, 0});
    f.span(kAtom_x)[2] = 3;
    f.add_bond(1, 2, 1);
    bond.launch({ctx, f, 0, 1});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -12 * std::log(2.));
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 12 * std::log(2.));
}

TEST_F(BondMorse, LaunchRejectsInvalidCountsBeforeReadingAnyTuple) {
    const int slots = static_cast<int>(f.meta.get(kBondPerAtom));
    f.span(kAtom_x)[1] = 3;
    f.meta.get(kEnergy) = 4;
    f.meta.get(kEnergyBond) = 2;
    f.meta.get(kStress).fill(7);
    for (int i = 0; i < 3; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 5;

    // A bad type in the first row must not mask a later count error.
    f.span(kAtom_bond_type)(0, 0) = -1;
    for (int count : {-1, slots + 1}) {
        f.span(kAtom_num_bond)[2] = count;
        f.rebuild_tag_index(0, 3);
        try {
            bond.launch({ctx, f, 0, 0, true, true});
            FAIL() << "Accepted bond count " << count;
        } catch (const std::runtime_error& e) {
            EXPECT_EQ(std::string(e.what()), "BondMorse: invalid bond count "
                                                 + std::to_string(count)
                                                 + " on row 2, expected [0, "
                                                 + std::to_string(slots) + "]");
        }
        EXPECT_EQ(f.meta.get(kEnergy), 4);
        EXPECT_EQ(f.meta.get(kEnergyBond), 2);
        for (double v : f.meta.get(kStress))
            EXPECT_EQ(v, 7);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(f.span(kAtom_fx)[i], 5);
            EXPECT_EQ(f.span(kAtom_fy)[i], 5);
            EXPECT_EQ(f.span(kAtom_fz)[i], 5);
        }
    }
    // Retry the failed revision without another invalidation.
    f.span(kAtom_num_bond)[2] = 0;
    f.span(kAtom_bond_type)(0, 0) = 0;
    bond.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 2.5);
}

TEST_F(BondMorse, LaunchRechecksCountsAfterFullAndEmptyRows) {
    f.span(kAtom_x)[1] = 3;
    ASSERT_EQ(f.span(kAtom_num_bond)[0], f.meta.get(kBondPerAtom));
    bond.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 0.5);

    f.span(kAtom_num_bond)[0] = -1;
    f.rebuild_tag_index(0, 3);
    EXPECT_THROW(bond.launch({ctx, f, 0, 1}), std::runtime_error);
    f.span(kAtom_num_bond)[0] = 0;
    bond.launch({ctx, f, 0, 1});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyBond), 0.5);
}

TEST_F(BondMorse, LaunchRejectsGrowthBeyondReservedTuples) {
    auto chain = atv_test::potentials::jittered_chain(4, 1., 16.);
    cpu::BondMorse term{{2}, {std::log(2.)}, {2}};
    term.build({ctx, chain});
    chain.add_bond(3, 0, 0);
    term.launch({ctx, chain, 0, 0});
    const double energy = chain.meta.get(kEnergy);
    chain.add_bond(0, 2, 0);
    EXPECT_THROW(term.launch({ctx, chain, 0, 1}), std::runtime_error);
    EXPECT_EQ(chain.meta.get(kEnergy), energy);
    term.destroy({ctx, chain});
}

TEST_F(BondMorse, LaunchMasksOverlapWithinBatchesAndIncludesRemainder) {
    cpu::Frame pairs{18};
    pairs.box = cpu::Box::cubic(16);
    pairs.rebuild_tag_index(0, 18);
    for (int i = 0; i < 18; ++i) {
        pairs.span(kAtom_x)[i] = i > 1 && i % 2 ? 3 : 0;
        pairs.span(kAtom_y)[i] = pairs.span(kAtom_z)[i] = 0;
        pairs.span(kAtom_fx)[i] = 0;
        if (i % 2)
            pairs.add_bond(i - 1, i, 0);
    }
    cpu::BondMorse term{{2}, {std::log(2.)}, {2}};
    term.build({ctx, pairs});
    term.launch({ctx, pairs, 0, 0, true, true});
    // One overlap contributes 18 and eight stretched bonds contribute 1/2 each.
    EXPECT_NEAR(pairs.meta.get(kEnergyBond), 22., 1e-12);
    EXPECT_NEAR(pairs.meta.get(kStress)[0], -24 * std::log(2.), 1e-12);
    for (int i = 0; i < 18; ++i) {
        const double expected = i < 2 ? 0. : (i % 2 ? -1. : 1.) * std::log(2.);
        EXPECT_NEAR(pairs.span(kAtom_fx)[i], expected, 1e-14);
    }
    term.destroy({ctx, pairs});
}

TEST_F(BondMorse, LaunchIsReproduciblePerThreadCount) {
    auto chain = atv_test::potentials::jittered_chain(8193, 1., 21.);
    chain.add_bond(8192, 0, 0);
    atv_test::potentials::expect_launch_bit_reproducible(
        [] { return cpu::BondMorse({2.5}, {1.75}, {1.25}); }, chain, ctx);
}

TEST_F(BondMorse, LaunchRejectsUnknownTypeBeforeWriting) {
    f.add_bond(1, 2, 2);
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
}

TEST_F(BondMorse, LaunchRejectsIncompleteTopologyEvenOnReuse) {
    f.add_bond(1, 2, 1);
    f.span(kAtom_bond_atom)(1, 0) = 123;
    for (int step : {0, 1})
        EXPECT_THROW(bond.launch({ctx, f, 0, step}), std::runtime_error);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
}
} // namespace
