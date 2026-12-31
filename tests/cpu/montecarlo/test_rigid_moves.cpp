#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <random>

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "mc_test_helpers.h"
#include "polymer_move_helpers.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::mc;
using atv_test::montecarlo::MoverHarness;

struct FixedMove : cpu::mc::internal::RigidMove
{
    using RigidMove::Kind;
    using RigidMove::propose;
    explicit FixedMove(Kind kind) : RigidMove(kind, std::numbers::pi) {}
    [[nodiscard]] std::string name() const override { return "fixed"; }
};

void dimers(cpu::Frame& frame)
{
    const TagInt tags[] = {7, 2, 19, 4};
    const double x[] = {9.5, 0.5, 2, 2};
    const double y[] = {4, 4, 4.25, 5.25};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_tag)[i] = tags[i];
        frame.span(kAtom_x)[i] = x[i];
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = 4;
        frame.span(kAtom_mass)[i] = i == 1 ? 3 : 1;
    }
    frame.span(kAtom_image)(1, 0) = 1;
    frame.rebuild_tag_index(0, 4);
    frame.add_bond(2, 7, 0);
    frame.add_bond(19, 4, 0);
}

TEST(RigidMove, ProposeQuarterTurnAndInverseAboutUnequalMassCenter)
{
    MoverHarness h(4);
    auto& f = h.frame;
    dimers(f);
    FixedMove move(FixedMove::Kind::Rotation);
    move.build({h.ctx, f});
    // C = (10.25,4,4). Cartesian quarter turn sends (x,y) to (-y,x) relative to C.
    move.propose(h.launch(), 0, Vec3::unit_z(), std::numbers::pi / 2);
    EXPECT_EQ(h.txn.size(), 2U);
    EXPECT_EQ(h.txn.require_log_proposal_ratio(), 0);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_x)[i], .25, 1e-12);
        EXPECT_EQ(f.span(kAtom_image)(i, 0), 1);
        EXPECT_NEAR(f.span(kAtom_y)[i], 3.25 + i, 1e-12);
    }
    move.propose(h.launch(), 0, Vec3::unit_z(), -std::numbers::pi / 2);
    EXPECT_NEAR(f.span(kAtom_x)[0], 9.5, 1e-12);
    EXPECT_NEAR(f.span(kAtom_x)[1], .5, 1e-12);
    EXPECT_EQ(f.span(kAtom_image)(0, 0), 0);
    EXPECT_EQ(f.span(kAtom_image)(1, 0), 1);
}

TEST(RigidMove, ProposeTranslationAdvancesOriginalImagesAndRollsBack)
{
    MoverHarness h(4);
    auto& f = h.frame;
    dimers(f);
    f.span(kAtom_image)(1, 0) = -3;
    FixedMove move(FixedMove::Kind::Translation);
    move.build({h.ctx, f});
    move.propose(h.launch(), 0, {.75, .25, 0}, 0);
    EXPECT_EQ(h.txn.require_log_proposal_ratio(), 0);
    EXPECT_EQ(f.span(kAtom_image)(0, 0), 1);
    EXPECT_EQ(f.span(kAtom_image)(1, 0), -3);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_x)[i], .25 + i, 1e-12);
        EXPECT_NEAR(f.span(kAtom_y)[i], 4.25, 1e-12);
    }
    h.txn.rollback(f);
    EXPECT_EQ(f.span(kAtom_x)[0], 9.5);
    EXPECT_EQ(f.span(kAtom_x)[1], .5);
    EXPECT_EQ(f.span(kAtom_image)(0, 0), 0);
    EXPECT_EQ(f.span(kAtom_image)(1, 0), -3);
}

TEST(RigidTranslateMove, ConstructorRejectsInvalidWidths)
{
    for (double d : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)RigidTranslateMove{d}, std::invalid_argument);
}

TEST(RigidRotateMove, ConstructorRejectsInvalidAngles)
{
    for (double a : {0., -1., 3.15, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)RigidRotateMove{a}, std::invalid_argument);
}

TEST(RigidTranslateMove, BuildRejectsMissingAndInvalidBonds)
{
    MoverHarness h(4);
    RigidTranslateMove move(1);
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    dimers(h.frame);
    h.frame.span(kAtom_bond_atom)(1, 0) = 2;
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    h.frame.span(kAtom_bond_atom)(1, 0) = 51;
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::runtime_error);
    h.frame.span(kAtom_bond_atom)(1, 0) = 7;
    h.frame.clear_tag_index();
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
}

TEST(RigidRotateMove, BuildRequiresExplicitPositiveFiniteBondedMasses)
{
    MoverHarness h(4);
    dimers(h.frame);
    RigidRotateMove move(1);
    h.frame.block("atoms").mark_unset("mass");
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    RigidTranslateMove translate(1);
    EXPECT_NO_THROW(translate.build({h.ctx, h.frame}));
    for (StorageReal m : {StorageReal{0}, StorageReal{-1}, std::numeric_limits<StorageReal>::infinity()})
    {
        h.frame.span(kAtom_mass)[1] = m;
        EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    }
}

TEST(RigidRotateMove, LaunchBootstrapLeavesRandomStreamAndPatchAlone)
{
    MoverHarness h(4);
    dimers(h.frame);
    RigidRotateMove move(1);
    const auto original = h.rng;
    move.build({h.ctx, h.frame});
    move.launch(h.launch(-1));
    EXPECT_EQ(original, h.rng);
    EXPECT_EQ(h.txn.verb(), Transaction::Verb::None);
}

TEST(RigidRotateMove, BuildRejectsPeriodicWinding)
{
    MoverHarness h(3);
    atv_test::montecarlo::initialize_polymer(h.frame, {{1, 2, 2}, {11, 2, 2}, {21, 2, 2}});
    h.frame.add_bond(13, 11, 0);
    RigidRotateMove move(1);
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
}

TEST(RigidMove, ProposeRejectsAChangedMinimumImageBeforeMutation)
{
    MoverHarness h(2);
    atv_test::montecarlo::initialize_polymer(h.frame, {{1, 1, 1}, {5, 5, 1}});
    h.frame.box = cpu::Box::cubic(10);
    FixedMove move(FixedMove::Kind::Rotation);
    move.build({h.ctx, h.frame});
    h.txn.begin(Transaction::Verb::None, h.frame);
    // (4,4,0) becomes (sqrt(32),0,0). Its minimum image points backwards.
    move.propose(h.launch(), 0, Vec3::unit_z(), -std::numbers::pi / 4);
    EXPECT_EQ(h.txn.verb(), Transaction::Verb::None);
    EXPECT_EQ(h.txn.size(), 0U);
    EXPECT_EQ(h.frame.span(kAtom_x)[1], 5);
}

TEST(RigidMove, ProposeFollowsLongChainsAcrossMultipleFaces)
{
    MoverHarness h(5);
    auto& f = h.frame;
    atv_test::montecarlo::initialize_polymer(f, {{9, 5, 5}, {2, 5, 5}, {5, 5, 5}, {8, 5, 5}, {1, 5, 5}});
    f.box = cpu::Box::cubic(10);
    FixedMove move(FixedMove::Kind::Rotation);
    move.build({h.ctx, f});
    move.propose(h.launch(), 0, Vec3::unit_z(), std::numbers::pi / 2);
    ASSERT_EQ(h.txn.size(), 5U);
    for (int i = 0; i < 5; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_x)[i], 5, 1e-12);
        EXPECT_NEAR(f.span(kAtom_y)[i] + 10 * f.span(kAtom_image)(i, 1), 3 * i - 1, 1e-12);
    }
}

TEST(RigidMove, ProposeTranslatesAcrossTiltedFace)
{
    MoverHarness h(2);
    auto& f = h.frame;
    atv_test::montecarlo::initialize_polymer(f, {{5, 9, 5}, {3, 0, 5}});
    Mat3 cell = Mat3::diagonal(10, 10, 10);
    cell(0, 1) = 2;
    f.box.set_cell(cell);
    FixedMove move(FixedMove::Kind::Translation);
    move.build({h.ctx, f});
    move.propose(h.launch(), 0, {0, 2, 0}, 0);
    ASSERT_EQ(h.txn.size(), 2U);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_x)[i], 3, 1e-12);
        EXPECT_NEAR(f.span(kAtom_y)[i], 1 + i, 1e-12);
        EXPECT_EQ(f.span(kAtom_image)(i, 1), 1 - i);
    }
}

TEST(RigidRotateMove, LaunchSamplesComponentsUniformlyIncludingBranchedRings)
{
    MoverHarness h(7);
    auto& f = h.frame;
    atv_test::montecarlo::initialize_polymer(
        f, {{1, 2, 3}, {2, 2, 3}, {2, 3, 3}, {3, 3, 3}, {6, 5, 3}, {7, 5, 3}, {8, 8, 8}});
    f.span(kAtom_num_bond)[3] = 0;
    f.span(kAtom_num_bond)[5] = 0;
    f.add_bond(11, 13, 0);
    f.span(kAtom_mass)[6] = 0;
    RigidRotateMove move(1);
    move.build({h.ctx, f});
    for (int i = 0; i < 24; ++i)
    {
        auto copy = h.rng;
        const auto component = random::UniformInt<std::size_t>(0, 1)(copy);
        move.launch(h.launch());
        ASSERT_EQ(h.txn.size(), component == 0 ? 4U : 2U);
        for (std::size_t j = 0; j < h.txn.size(); ++j)
        {
            const int row = h.txn.touched(j);
            EXPECT_EQ(row < 4, component == 0);
            EXPECT_LT(row, 6);
        }
        h.txn.rollback(f);
    }
}

TEST(RigidTranslateMove, LaunchRefreshesAfterCommittedAndRejectedGraphEdits)
{
    MoverHarness h(4);
    auto& f = h.frame;
    dimers(f);
    RigidTranslateMove move(1);
    move.build({h.ctx, f});
    // Join both dimers. Then remove the bridge in a rejected transaction.
    f.add_bond(7, 19, 0);
    f.build_special_list();
    h.txn.mark_connectivity_changed();
    h.txn.begin(Transaction::Verb::None, f);
    move.launch(h.launch());
    EXPECT_EQ(h.txn.size(), 4U);
    h.txn.rollback(f);
    h.txn.begin(Transaction::Verb::Displace, f, 4);
    for (int i = 0; i < 4; ++i)
        h.txn.record_touch(f, i);
    h.txn.mark_connectivity_changed();
    f.span(kAtom_num_bond)[0] = 0;
    f.build_special_list();
    h.txn.rollback(f);
    h.txn.begin(Transaction::Verb::None, f);
    move.launch(h.launch());
    EXPECT_EQ(h.txn.size(), 4U);
}

TEST(RigidMove, ProposeGivesTheMetropolisProbabilityForTheAnalyticDimer)
{
    // Shifted LJ 12-6, rc=2.5, only cross-dimer pairs, kBT=1. The
    // quarter turn raises U by 0.13254366325868838 (Metropolis et al., 1953).
    for (unsigned seed : {1U, 2U})
    {
        atv_test::montecarlo::PolicyHarness h;
        h.frame.box = cpu::Box::cubic(10);
        dimers(h.frame);
        h.rng.seed(seed);
        auto copy = h.rng;
        const bool accept = random::UniformReal(0, 1)(copy) < 0.875864690164739;
        cpu::Metropolis policy(1, h.rng);
        h.frame.meta.get(kEnergy) = -0.33554567796824275;
        policy.on_start(h.state());
        FixedMove move(FixedMove::Kind::Rotation);
        move.build({h.ctx, h.frame});
        move.propose({h.ctx, h.frame, 0, 0}, 0, Vec3::unit_z(), std::numbers::pi / 2);
        h.frame.meta.get(kEnergy) = -0.20300201470955437;
        EXPECT_EQ(policy.after_stages(h.state()), accept ? Outcome::Commit : Outcome::Rollback);
    }
}
} // namespace
