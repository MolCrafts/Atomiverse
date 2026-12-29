#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/interchain_bridge_move.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "polymer_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;
using atv_test::montecarlo::polymer_point;
constexpr double half_pi = std::numbers::pi / 2;

// Two eight-bead paths cross the periodic seam. The axial construction in
// test_bridge_closure gives d=1.5 for both, then d=1.2 and 1.8.
void mark(cpu::Frame& frame, bool angles = true)
{
    const auto tag = [](int i) -> TagInt { return 10 * i + 9; };
    frame.box = cpu::Box::cubic(30);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    const std::array<Vec3, 8> path = {Vec3{-1, 0, 1},
                                      {0, 0, 1},
                                      {0, 0, 0},
                                      {5. / 12, .909059342886309, 0},
                                      {13. / 12, .60349317721024, -.679841800678349},
                                      {1.5, 0, 0},
                                      {3.5, 0, 1},
                                      {4, 0, 1}};
    for (int i = 0; i < 16; ++i)
    {
        auto p = path[i % 8] + Vec3{i < 8 ? .1 : -.2, .5, .4};
        std::array<ImageInt, 3> image{};
        frame.box.wrap_into(p.x(), p.y(), p.z(), image.data());
        frame.span(kAtom_tag)[i] = tag(i);
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = p.x();
        frame.span(kAtom_y)[i] = p.y();
        frame.span(kAtom_z)[i] = p.z();
        for (int d = 0; d < 3; ++d)
            frame.span(kAtom_image)(i, d) = image[d];
        frame.span(cpu::kAtomGroupMask)[i] = i % 8 == 3 ? 1 : i % 8 == 4 ? 2 : 0;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 16);

    for (int i = 0; i < 16; ++i)
    {
        if (i % 8 < 7)
            frame.add_bond(tag(i == 11 ? i + 1 : i), tag(i == 11 ? i : i + 1), 2);
        if (angles && i % 8 < 6)
            frame.add_angle(tag(i + 2), tag(i + 1), tag(i), 3);
    }
    frame.build_special_list();
}

struct TrialEnergy : cpu::Potential
{
    bool fail = false;
    double cost = 0;
    [[nodiscard]] std::string name() const override { return "trial_energy"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        const auto& txn = *ctx.runtime.mc.proposal;
        if (txn.connectivity_changed() && txn.size() == 12 && ctx.frame.span(kAtom_special)(3, 1) == 129)
        {
            if (fail)
                throw std::runtime_error("trial failed");
            ctx.frame.meta.get(kEnergy) += cost;
        }
    }
};

struct InterchainBridgeMove : testing::Test
{
    cpu::Frame frame{16};
    cpu::mc::InterchainBridgeMove move{.5, half_pi};
    TrialEnergy energy;
    cpu::mc::MC mc{1., 7};
    void configure(bool angles = true)
    {
        mark(frame, angles);
        mc.set_units("lj");
        mc.set_mover_ref(move);
        mc.set_neighbor(cpu::NeighborList<>{.5, .1});
        mc.set_evaluator_ref(energy);
        mc.build();
        mc.run(frame, 0);
    }
    void check_restored(cpu::Frame& before)
    {
        EXPECT_EQ(frame.meta.get(kEnergy), before.meta.get(kEnergy));
        EXPECT_EQ(mc.current_energy(), before.meta.get(kEnergy));
        for (int i = 0; i < 16; ++i)
        {
            EXPECT_EQ((polymer_point(frame, i) - polymer_point(before, i)).norm(), 0);
            for (int d = 0; d < 3; ++d)
            {
                EXPECT_EQ(frame.span(kAtom_image)(i, d), before.span(kAtom_image)(i, d));
                EXPECT_EQ(frame.span(kAtom_nspecial)(i, d), before.span(kAtom_nspecial)(i, d));
            }
            for (int j = 0; j < before.span(kAtom_nspecial)(i, 2); ++j)
                EXPECT_EQ(frame.span(kAtom_special)(i, j), before.span(kAtom_special)(i, j));
            ASSERT_EQ(frame.span(kAtom_num_bond)[i], before.span(kAtom_num_bond)[i]);
            for (int j = 0; j < before.span(kAtom_num_bond)[i]; ++j)
            {
                EXPECT_EQ(frame.span(kAtom_bond_atom)(i, j), before.span(kAtom_bond_atom)(i, j));
                EXPECT_EQ(frame.span(kAtom_bond_type)(i, j), before.span(kAtom_bond_type)(i, j));
            }
            ASSERT_EQ(frame.span(kAtom_num_angle)[i], before.span(kAtom_num_angle)[i]);
            if (before.span(kAtom_num_angle)[i])
            {
                EXPECT_EQ(frame.span(kAtom_angle_type)(i, 0), 3);
                for (int j = 0; j < 2; ++j)
                    EXPECT_EQ(frame.span(kAtom_angle_atom)(i, j), before.span(kAtom_angle_atom)(i, j));
            }
        }
    }
};

TEST_F(InterchainBridgeMove, ConstructorRejectsInvalidCutoffOrAngle)
{
    EXPECT_THROW(cpu::mc::InterchainBridgeMove(0), std::invalid_argument);
    EXPECT_THROW(cpu::mc::InterchainBridgeMove(1, -1), std::invalid_argument);
    EXPECT_THROW(cpu::mc::InterchainBridgeMove(1, std::numbers::pi), std::invalid_argument);
}
TEST_F(InterchainBridgeMove, BuildRejectsMissingOrMalformedSelection)
{
    atv_test::montecarlo::MoverHarness h(16);
    cpu::mc::InterchainBridgeMove unfiltered(.5);
    auto build = [&] { unfiltered.build({h.ctx, h.frame}); };
    EXPECT_THROW(build(), std::invalid_argument);
    mark(h.frame);
    h.frame.span(cpu::kAtomGroupMask)[3] = 2;
    EXPECT_THROW(build(), std::invalid_argument);
    h.frame.span(cpu::kAtomGroupMask)[2] = 1;
    h.frame.span(cpu::kAtomGroupMask)[4] = 0;
    EXPECT_THROW(build(), std::invalid_argument);
}

TEST_F(InterchainBridgeMove, LaunchReversesMixedOwnershipAndPeriodicShells)
{
    configure(false);
    energy.cost = -1000;
    auto before = frame;
    mc.run(frame, 1);
    ASSERT_EQ(mc.accepts(), 1);
    ASSERT_TRUE(move.last_proposal());
    const double log_ratio = move.last_proposal()->log_ratio;
    constexpr double tol = sizeof(StorageReal) == 8 ? 1e-10 : 1e-4;
    EXPECT_NEAR(log_ratio, -.25663479155288466, tol);
    auto rebuilt = frame;
    rebuilt.build_special_list();
    for (int i = 0; i < 16; ++i)
    {
        if (i % 8 != 3 && i % 8 != 4)
        {
            EXPECT_EQ((polymer_point(frame, i) - polymer_point(before, i)).norm(), 0);
        }
        for (int d = 0; d < 3; ++d)
            ASSERT_EQ(frame.span(kAtom_nspecial)(i, d), rebuilt.span(kAtom_nspecial)(i, d));
        for (int j = 0; j < rebuilt.span(kAtom_nspecial)(i, 2); ++j)
            EXPECT_EQ(frame.span(kAtom_special)(i, j), rebuilt.span(kAtom_special)(i, j));
    }
    mc.run(frame, 1);
    ASSERT_TRUE(move.last_proposal());
    EXPECT_NEAR(move.last_proposal()->log_ratio, -log_ratio, tol);
    EXPECT_EQ(mc.accepts(), 1);
    check_restored(rebuilt);
}
TEST_F(InterchainBridgeMove, LaunchRestoresAllRowsOnMetropolisRejection)
{
    configure();
    energy.cost = 1000;
    auto before = frame;
    mc.run(frame, 1);
    ASSERT_TRUE(move.last_proposal());
    EXPECT_EQ(mc.accepts(), 0);
    check_restored(before);
}
TEST_F(InterchainBridgeMove, LaunchRestoresAllRowsOnScoringFailure)
{
    configure();
    energy.fail = true;
    auto before = frame;
    EXPECT_THROW(mc.run(frame, 1), std::runtime_error);
    ASSERT_TRUE(move.last_proposal());
    check_restored(before);
}
TEST_F(InterchainBridgeMove, LaunchRequiresCoverageUnderSelector)
{
    mark(frame);
    mc.set_mover(cpu::mc::MoveSelector{}.add(cpu::mc::InterchainBridgeMove{.5}, 1));
    mc.set_evaluator_ref(energy);
    mc.set_neighbor(cpu::NeighborList<>{.4, .2});
    mc.build();
    EXPECT_THROW(mc.run(frame, 1), std::runtime_error);
}

TEST_F(InterchainBridgeMove, BuildRequiresNeighborList)
{
    mc.set_mover_ref(move);
    mc.set_evaluator_ref(energy);
    EXPECT_THROW(mc.build(), std::runtime_error);
}
} // namespace
