#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "mc_test_helpers.h"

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
} // namespace
