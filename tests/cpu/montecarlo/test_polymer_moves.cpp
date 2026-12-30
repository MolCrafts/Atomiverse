/// @file tests/cpu/montecarlo/test_polymer_moves.cpp
/// @brief Unit tests of the polymer Movers (cpu/montecarlo/polymer_moves.h),
///        one `launch()` on a chain of a few beads each: torsion, ConRot,
///        parallel rotation, (generalized) reptation, atom-identity exchange,
///        and the extended CBMC move's energy replay and rollback through a
///        zero/one-sweep `MC::run`.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include "polymer_helpers.h"

using namespace ATV;
using atv_test::montecarlo::check_closure;
using atv_test::montecarlo::initialize_polymer;
using atv_test::montecarlo::polymer_point;

namespace
{
struct CandidateEnergy : cpu::Potential
{
    [[nodiscard]] std::string name() const override { return "cbmc_candidate_energy"; }
    int calls = 0;
    bool fail = false;
    void launch(const cpu::LaunchContext& ctx) override
    {
        ++calls;
        EXPECT_TRUE(ctx.runtime.exec.trial_evaluation);
        EXPECT_GE(ctx.runtime.mc.proposal->patch().capacity(), 1);
        EXPECT_FALSE(ctx.forces_requested);
        if (fail)
            throw std::runtime_error("candidate score failed");
        ctx.frame.meta.get(kEnergy) += (polymer_point(ctx.frame, 1) - polymer_point(ctx.frame, 0)).norm_squared();
    }
};
} // namespace

TEST(TorsionMove, LaunchPreservesCrossBoundaryBondLengthsAndRollsBack)
{
    cpu::Frame frame(4);
    initialize_polymer(frame, {{28, 15, 15}, {29.5, 15, 15}, {0.5, 16, 15}, {1.5, 16, 16}});
    const cpu::Frame before = frame;
    cpu::Context context;
    std::mt19937_64 rng(1232);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::TorsionMove move({{11, 12}}, 1.2);
    cpu::LaunchContext launch{context, frame, 0, 0};
    move.launch(launch);
    ASSERT_EQ(txn.size(), 3u);
    EXPECT_DOUBLE_EQ(txn.require_log_proposal_ratio(), 0.0);
    EXPECT_GT(std::abs(frame.span(kAtom_z)[2] - before.span(kAtom_z)[2]), 1e-3);
    const auto length = [](cpu::Frame& f, int i) {
        auto v = polymer_point(f, i) - polymer_point(f, i - 1);
        f.box.min_image(v.x(), v.y(), v.z());
        return v.norm();
    };
    auto before_coords = before;
    for (int i = 1; i < 4; ++i)
        EXPECT_NEAR(length(frame, i), length(before_coords, i), 1e-5);
    txn.rollback(frame);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        EXPECT_EQ(frame.span(kAtom_z)[i], before.span(kAtom_z)[i]);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(frame.span(kAtom_image)(i, d), before.span(kAtom_image)(i, d));
    }
}

TEST(PolymerClosureMove, ConstructorRejectsWrongPathLengths)
{
    struct CustomClosure : cpu::mc::PolymerClosureMove
    {
        CustomClosure(std::vector<TagInt> path, bool parallel)
            : PolymerClosureMove({std::move(path)}, 0.2, parallel, true)
        {
        }
    };

    EXPECT_THROW(CustomClosure({11, 12, 13, 14, 15, 16, 17, 18, 19}, false), std::invalid_argument);
    EXPECT_THROW(CustomClosure({11, 12, 13, 14, 15, 16, 17}, false), std::invalid_argument);
    EXPECT_THROW(CustomClosure({11, 12, 13, 14, 15, 16, 17}, true), std::invalid_argument);
    EXPECT_THROW(CustomClosure({11, 12, 13, 14, 15}, true), std::invalid_argument);
}

TEST(ConRotMove, LaunchClosesAnchorsAndPreservesBondsAndAngles)
{
    cpu::Frame frame(8);
    initialize_polymer(
        frame, {{3, 6, 10}, {4, 6, 10}, {5, 7, 10}, {6, 7, 12}, {7, 9, 13}, {8, 9, 12}, {9, 9, 13}, {10, 8, 12}});
    auto before = frame;
    cpu::Context context;
    std::mt19937_64 rng(973);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::ConRotMove move({{11, 12, 13, 14, 15, 16, 17, 18}}, 0.02);
    cpu::LaunchContext launch{context, frame, 0, 0};
    move.launch(launch);
    ASSERT_EQ(txn.size(), 4u);
    EXPECT_TRUE(std::isfinite(txn.require_log_proposal_ratio()));
    EXPECT_GT((polymer_point(frame, 2) - polymer_point(before, 2)).norm(), 1e-6);
    for (const int i : {0, 1, 6, 7})
        EXPECT_DOUBLE_EQ((polymer_point(frame, i) - polymer_point(before, i)).norm(), 0);
    for (int i = 1; i < frame.nlocal(); ++i)
    {
        const auto b = polymer_point(frame, i) - polymer_point(frame, i - 1);
        const auto b0 = polymer_point(before, i) - polymer_point(before, i - 1);
        EXPECT_NEAR(b.norm(), b0.norm(), 1e-5);
        if (i + 1 < frame.nlocal())
        {
            const auto next = polymer_point(frame, i + 1) - polymer_point(frame, i);
            const auto next0 = polymer_point(before, i + 1) - polymer_point(before, i);
            EXPECT_NEAR(b.normalized().dot(next.normalized()), b0.normalized().dot(next0.normalized()), 1e-5);
        }
    }
}

TEST(ParallelRotationMove, LaunchTranslatesOutgoingChainRigidly)
{
    cpu::Frame frame(7);
    initialize_polymer(frame, {{3, 6, 10}, {4, 6, 10}, {5, 7, 10}, {6, 7, 12}, {7, 9, 13}, {8, 9, 12}, {9, 9, 13}});
    auto before = frame;
    cpu::Context context;
    std::mt19937_64 rng(973);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::ParallelRotationMove move({{11, 12, 13, 14, 15, 16}}, 0.02);
    cpu::LaunchContext launch{context, frame, 0, 0};
    move.launch(launch);
    ASSERT_EQ(txn.size(), 5u);
    const auto shift = polymer_point(frame, 3) - polymer_point(before, 3);
    EXPECT_GT(shift.norm(), 1e-6);
    for (int i = 4; i < frame.nlocal(); ++i)
    {
        const auto delta = polymer_point(frame, i) - polymer_point(before, i);
        EXPECT_NEAR((delta - shift).norm(), 0, 1e-5);
    }
}

TEST(ExtendedCBMCMove, LaunchReplaysEnergyAndRollsBackFailedCandidate)
{
    cpu::Frame frame(4);
    initialize_polymer(frame, {{7, 12, 12}, {8, 12, 12}, {9, 12, 12}, {8, 13, 12}});
    frame.span(kAtom_num_bond)[2] = 0;
    frame.add_bond(12, 14, 0);
    frame.build_special_list();
    frame.span(kAtom_image)(1, 0) = 3;
    const auto start = polymer_point(frame, 1);
    CandidateEnergy energy;
    cpu::mc::MC mc(1.0, 975);
    mc.set_evaluator_ref(energy);
    mc.set_mover(cpu::mc::ExtendedCBMCMove({{11, 12, 13}}, 3, 0.5, 1.0));
    mc.build();
    ASSERT_EQ(mc.run(frame, 0), 0);
    ASSERT_EQ(energy.calls, 1);
    const auto initial_energy = frame.meta.get(kEnergy);
    energy.fail = true;
    EXPECT_THROW(mc.run(frame, 1), std::runtime_error);
    EXPECT_DOUBLE_EQ((polymer_point(frame, 1) - start).norm(), 0);
    EXPECT_EQ(frame.span(kAtom_image)(1, 0), 3);
    EXPECT_EQ(frame.meta.get(kEnergy), initial_energy);
    EXPECT_EQ(mc.attempts(), 0);
    energy.fail = false;
    EXPECT_EQ(mc.run(frame, 1), 1);
    EXPECT_GE(energy.calls,
              9); // bootstrap, failed score, two trial pools, final score
    const auto energy_ref = (polymer_point(frame, 1) - polymer_point(frame, 0)).norm_squared();
    EXPECT_NEAR(mc.current_energy(), energy_ref, 1e-10);
}

TEST(GeneralizedReptationMove, LaunchRestoresBondAndExclusionListsOnRollback)
{
    cpu::Frame frame(6);
    initialize_polymer(frame, {{3, 6, 10}, {4, 6, 10}, {5, 6, 10}, {6, 9, 12}, {7, 9, 12}, {8, 9, 12}});
    // Split the chain after row 2. Its bond to row 3 is stored on row 2.
    frame.span(kAtom_num_bond)[2] = 0;
    frame.build_special_list();

    cpu::Context context;
    std::mt19937_64 rng(1934);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::GeneralizedReptationMove move(0.7);
    move.build({context, frame});
    const auto before = frame;
    cpu::LaunchContext launch{context, frame, 0, 0};
    for (int i = 0; i < 10 && !txn.connectivity_changed(); ++i)
        move.launch(launch);
    ASSERT_TRUE(txn.connectivity_changed());
    EXPECT_EQ(txn.size(), 6u);
    EXPECT_TRUE(std::isfinite(txn.require_log_proposal_ratio()));

    const auto nspecial = frame.span(kAtom_nspecial);
    EXPECT_EQ(std::accumulate(frame.span(kAtom_num_bond).data(), frame.span(kAtom_num_bond).data() + frame.nlocal(), 0),
              4);
    int endpoints = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
        endpoints += static_cast<int>(nspecial(i, 0) == 1);
    EXPECT_EQ(endpoints, 4);

    txn.rollback(frame);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        EXPECT_EQ(frame.span(kAtom_x)[i], before.span(kAtom_x)[i]);
        EXPECT_EQ(frame.span(kAtom_num_bond)[i], before.span(kAtom_num_bond)[i]);
        EXPECT_EQ(frame.span(kAtom_bond_atom)(i, 0), before.span(kAtom_bond_atom)(i, 0));
        for (int col = 0; col < 3; ++col)
            EXPECT_EQ(frame.span(kAtom_nspecial)(i, col), before.span(kAtom_nspecial)(i, col));
    }
}

TEST(ReptationMove, LaunchLogProposalRatioAccountsForBothEndpointDensities)
{
    cpu::Frame frame(4);
    initialize_polymer(frame, {{6, 6, 10}, {7, 6, 10}, {8, 6, 10}, {9, 6, 10}});
    cpu::Context context;
    std::mt19937_64 rng(191);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    constexpr double sigma = 0.7;
    cpu::mc::ReptationMove move({{11, 12, 13, 14}}, sigma);
    cpu::LaunchContext launch{context, frame, 0, 0};
    move.launch(launch);
    ASSERT_EQ(txn.size(), 4u);
    double sum_squared = 0;
    for (int i = 1; i < 4; ++i)
        sum_squared += (polymer_point(frame, i) - polymer_point(frame, i - 1)).norm_squared();
    EXPECT_NEAR(txn.require_log_proposal_ratio(), (sum_squared - 3.0) / (2 * sigma * sigma), 1e-5);
}

TEST(AtomIdentityExchangeMove, BuildIndexesAllOwnedTags)
{
    cpu::Context context;
    cpu::mc::AtomIdentityExchangeMove move({{17, 83}});
    cpu::Component& component = move;
    cpu::Frame frame(2);
    frame.span(kAtom_tag)[0] = 17;
    frame.span(kAtom_tag)[1] = 83;
    for (int count : {0, 1, 2})
    {
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, count);
        component.build({context, frame});
        const auto& index = frame.meta.get(cpu::kTagIndex);
        EXPECT_EQ(index.at(17), 0);
        EXPECT_EQ(index.at(83), 1);
    }
}

TEST(AtomIdentityExchangeMove, BuildRejectsDuplicateOrMissingTagsDespiteStaleIndex)
{
    cpu::Context context;
    cpu::mc::AtomIdentityExchangeMove move({{17, 83}});
    cpu::Component& component = move;
    cpu::Frame frame(2);
    frame.span(kAtom_tag)[0] = 17;
    frame.span(kAtom_tag)[1] = 83;
    frame.rebuild_tag_index(0, 2);
    frame.span(kAtom_tag)[1] = 17;
    EXPECT_THROW(component.build({context, frame}), std::runtime_error);
    frame.span(kAtom_tag)[1] = 42;
    EXPECT_THROW(component.build({context, frame}), std::invalid_argument);
}

TEST(AtomIdentityExchangeMove, LaunchIsInvolutionAtFixedComposition)
{
    cpu::Context context;
    std::mt19937_64 rng(33);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::AtomIdentityExchangeMove move({{17, 83}});
    cpu::Frame frame(6);
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_tag)[i] = 17 + 33 * i;
        frame.span(kAtom_mass)[i] = 1 + i;
        frame.span(kAtom_charge)[i] = 1 - i;
        frame.span(kAtom_x)[i] = 3 + i * i;
        frame.span(kAtom_y)[i] = 5 - i;
        frame.span(kAtom_z)[i] = 7 + i;
        for (int d = 0; d < 3; ++d)
            frame.span(kAtom_image)(i, d) = (1 - i) * (d + 1);
    }
    frame.rebuild_tag_index(0, 6);
    cpu::LaunchContext launch{context, frame, 0, 0};
    for (bool bonded : {false, true})
    {
        if (bonded)
        {
            frame.add_bond(17, 50, 1);
            frame.add_bond(50, 83, 1);
            frame.add_angle(116, 149, 182, 0); // unrelated
            frame.add_angle(17, 50, 83, 1);    // maps to its own reversal
            frame.add_angle(17, 50, 116, 2);
            frame.add_angle(116, 50, 83, 2);
            for (int copy = 0; copy < 2; ++copy)
            {
                frame.add_dihedral(17, 50, 116, 149, 3);
                frame.add_dihedral(149, 116, 50, 83, 3);
            }
            frame.add_dihedral(17, 50, 116, 182, 4);
            frame.add_dihedral(83, 50, 116, 182, 4);
            frame.add_improper(17, 50, 116, 182, 5);
            frame.add_improper(83, 50, 116, 182, 5);
            frame.add_improper(17, 50, 83, 116, 6);
            frame.add_improper(83, 50, 17, 116, 6);
            // Simulate a stale partial index after row compaction.
            frame.meta.get(cpu::kTagIndex)[17] = 3;
            frame.meta.get(cpu::kTagIndex).erase(116);
        }
        const cpu::Frame before = frame;
        auto check = [&](bool swapped) {
            for (int i = 0; i < 6; ++i)
            {
                const int source = swapped && i < 3 ? 2 - i : i;
                EXPECT_EQ(frame.span(kAtom_x)[i], before.span(kAtom_x)[source]);
                EXPECT_EQ(frame.span(kAtom_y)[i], before.span(kAtom_y)[source]);
                EXPECT_EQ(frame.span(kAtom_z)[i], before.span(kAtom_z)[source]);
                for (int d = 0; d < 3; ++d)
                    EXPECT_EQ(frame.span(kAtom_image)(i, d), before.span(kAtom_image)(source, d));
                EXPECT_EQ(frame.span(kAtom_tag)[i], before.span(kAtom_tag)[i]);
                EXPECT_EQ(frame.span(kAtom_mass)[i], before.span(kAtom_mass)[i]);
                EXPECT_EQ(frame.span(kAtom_charge)[i], before.span(kAtom_charge)[i]);
            }
            if (bonded)
            {
                const auto unchanged = [&](const auto& key) {
                    const auto saved = before.span(key);
                    const auto live = std::as_const(frame).span(key);
                    ASSERT_EQ(live.cols(), saved.cols());
                    EXPECT_EQ(std::memcmp(live.data(), saved.data(), frame.nlocal() * saved.cols() * sizeof(saved[0])),
                              0);
                };
                unchanged(kAtom_num_bond);
                unchanged(kAtom_bond_type);
                unchanged(kAtom_bond_atom);
                unchanged(kAtom_num_angle);
                unchanged(kAtom_angle_type);
                unchanged(kAtom_angle_atom);
                unchanged(kAtom_num_dihedral);
                unchanged(kAtom_dihedral_type);
                unchanged(kAtom_dihedral_atom);
                unchanged(kAtom_num_improper);
                unchanged(kAtom_improper_type);
                unchanged(kAtom_improper_atom);
            }
        };
        move.launch(launch);
        EXPECT_EQ(txn.size(), 2u);
        EXPECT_EQ(txn.require_log_proposal_ratio(), 0);
        EXPECT_FALSE(txn.connectivity_changed());
        check(true);
        txn.rollback(frame);
        check(false);
        move.launch(launch);
        move.launch(launch);
        check(false);
    }
}

TEST(AtomIdentityExchangeMove, LaunchRejectsInvalidSitesBeforeTouchingRows)
{
    cpu::Context context;
    std::mt19937_64 rng(33);
    cpu::mc::Transaction txn;
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    cpu::mc::AtomIdentityExchangeMove move({{11, 13}});
    cpu::Frame base(5);
    for (int i = 0; i < 5; ++i)
    {
        base.span(kAtom_tag)[i] = 11 + i;
        base.span(kAtom_x)[i] = 2 * i;
        base.span(kAtom_image)(i, 1) = i;
    }
    base.rebuild_tag_index(0, 5);
    auto reject = [&](cpu::Frame frame) {
        cpu::LaunchContext launch{context, frame, 0, 0};
        EXPECT_THROW(move.launch(launch), std::invalid_argument);
        EXPECT_EQ(txn.size(), 0u);
        for (int i = 0; i < 5; ++i)
        {
            EXPECT_EQ(frame.span(kAtom_x)[i], 2 * i);
            EXPECT_EQ(frame.span(kAtom_image)(i, 1), i);
        }
    };
    auto unbonded = base;
    unbonded.add_angle(11, 12, 13, 0);
    reject(unbonded);
    auto direct = base;
    direct.add_bond(11, 13, 0);
    reject(direct);
    base.add_bond(11, 12, 0);
    reject(base);
    auto other = base;
    other.add_bond(14, 13, 0);
    reject(other);
    auto mismatch = base;
    mismatch.add_bond(12, 13, 1);
    reject(mismatch);
    base.add_bond(12, 13, 0);
    auto duplicate = base;
    duplicate.add_bond(12, 11, 0);
    reject(duplicate);
    auto branch = base;
    branch.add_bond(11, 15, 0);
    reject(branch);
    auto angle = base;
    angle.add_angle(14, 12, 11, 0);
    reject(angle);
    auto dihedral = base;
    dihedral.add_dihedral(12, 14, 15, 13, 0);
    reject(dihedral);
    auto improper = base;
    improper.add_improper(12, 14, 11, 15, 0);
    reject(improper);
    auto angle_type = angle;
    angle_type.add_angle(13, 12, 14, 1);
    reject(angle_type);
    angle.add_angle(13, 12, 14, 0);
    angle.add_angle(11, 12, 14, 0);
    reject(angle);
    auto centered = base;
    centered.add_angle(12, 11, 14, 0);
    centered.add_angle(12, 13, 14, 0);
    reject(centered);
    auto repeated = base;
    repeated.add_angle(11, 12, 11, 0);
    repeated.add_angle(13, 12, 13, 0);
    reject(repeated);
    auto interior = base;
    interior.add_dihedral(12, 14, 11, 15, 0);
    interior.add_dihedral(12, 14, 13, 15, 0);
    reject(interior);
    auto path = base;
    path.add_dihedral(11, 12, 14, 15, 0);
    auto wrong_partner = path;
    wrong_partner.add_dihedral(13, 12, 15, 14, 0);
    reject(wrong_partner);
    path.add_dihedral(15, 14, 12, 13, 0);
    path.add_dihedral(13, 12, 14, 15, 0);
    reject(path);
    auto owner = base;
    owner.add_improper(12, 11, 14, 15, 0);
    reject(owner);
    auto reordered = improper;
    reordered.add_improper(15, 14, 13, 12, 0);
    reject(reordered);
    improper.add_improper(12, 14, 13, 15, 0);
    auto missing = improper;
    missing.span(kAtom_improper_atom)(3, 2) = 99;
    missing.span(kAtom_improper_atom)(3, 5) = 99;
    reject(missing);
    improper.add_improper(12, 14, 13, 15, 0);
    reject(improper);
    base.span(kAtom_bond_atom)(0, 0) = 99;
    cpu::LaunchContext launch{context, base, 0, 0};
    EXPECT_THROW(move.launch(launch), std::runtime_error);
    EXPECT_EQ(txn.size(), 0u);
}

TEST(CBMCMove, ConstructorRejectsDuplicateTags)
{
    EXPECT_THROW(cpu::mc::CBMCMove({{11, 12, 11}}, 1, 1, 0), std::invalid_argument);
}

TEST(CBMCMove, LaunchScoresOnlyMovingCoordinatesAndRestoresImages)
{
    cpu::mc::CBMCMove terminal({{11, 12, 13}}, 3, 0.5, 1);
    atv_test::montecarlo::check_cbmc_coordinates(terminal, 12);
    cpu::mc::CBMCMove unbiased({{11, 12, 13}}, 1, 0.5, 0);
    atv_test::montecarlo::check_cbmc_coordinates(unbiased, 0);
}

TEST(ExtendedCBMCMove, LaunchScoresOnlyMovingCoordinatesAndRestoresImages)
{
    cpu::mc::ExtendedCBMCMove bridge({{11, 12, 13, 14}}, 3, 0.5, 1);
    atv_test::montecarlo::check_cbmc_coordinates(bridge, 12);
}

TEST(CBMCMove, LaunchTranslatesOnlySinglyAttachedTrees)
{
    atv_test::montecarlo::check_cbmc_trees<cpu::mc::CBMCMove>(false);
}

TEST(ExtendedCBMCMove, LaunchTranslatesOnlySinglyAttachedTrees)
{
    atv_test::montecarlo::check_cbmc_trees<cpu::mc::ExtendedCBMCMove>(true);
}

TEST(CBMCMove, LaunchRejectsForksChordsAndDuplicateEdges)
{
    atv_test::montecarlo::check_cbmc_invalid_edges<cpu::mc::CBMCMove>();
}

TEST(ExtendedCBMCMove, LaunchRejectsForksChordsAndDuplicateEdges)
{
    atv_test::montecarlo::check_cbmc_invalid_edges<cpu::mc::ExtendedCBMCMove>();
}

TEST(ConRotMove, LaunchWeightsBothLocalRoots) { check_closure<cpu::mc::ConRotMove, 8>(false); }
TEST(ParallelRotationMove, LaunchWeightsBothLocalRoots) { check_closure<cpu::mc::ParallelRotationMove, 6>(false); }
TEST(ConRotMove, LaunchIncludesUnequalRootCountsInBothDirections)
{
    check_closure<cpu::mc::ConRotMove, 8>(false, true);
}
TEST(ParallelRotationMove, LaunchSamplesBothDirectionsWithRigidTail)
{
    check_closure<cpu::mc::ParallelRotationMove, 6>(false, true);
}
TEST(ConRotMove, LaunchRejectsSingularPlanarChain) { check_closure<cpu::mc::ConRotMove, 8>(true); }
TEST(ParallelRotationMove, LaunchRejectsSingularPlanarChain) { check_closure<cpu::mc::ParallelRotationMove, 6>(true); }

TEST(GeneralizedReptationMove, BuildRejectsRingsAndInvalidBendingTopology)
{
    atv_test::montecarlo::MoverHarness h(4);
    auto& f = h.frame;
    initialize_polymer(f, {{1, 2, 3}, {2, 2, 3}, {3, 3, 3}, {4, 3, 3}});
    cpu::mc::GeneralizedReptationMove move(1.);
    auto build = [&] { move.build({h.ctx, f}); };
    auto linear = f;
    f.add_bond(14, 11, 0);
    EXPECT_THROW(build(), std::invalid_argument);
    f = linear;
    f.add_bond(12, 14, 0);
    EXPECT_THROW(build(), std::invalid_argument);
    f = linear;
    f.add_angle(11, 12, 13, 2);
    EXPECT_THROW(build(), std::invalid_argument);
    f.add_angle(14, 13, 12, 2);
    EXPECT_NO_THROW(build());
    auto valid = f;
    f.add_angle(14, 13, 12, 2);
    EXPECT_THROW(build(), std::invalid_argument);
    f = valid;
    f.span(kAtom_angle_type)(2, 0) = 3;
    EXPECT_THROW(build(), std::invalid_argument);
    f = valid;
    f.span(kAtom_angle_atom)(2, 0) = 11;
    EXPECT_THROW(build(), std::invalid_argument);
    f = valid;
    f.add_dihedral(11, 12, 13, 14, 0);
    EXPECT_THROW(build(), std::invalid_argument);
    f = valid;
    f.add_improper(11, 12, 13, 14, 0);
    EXPECT_THROW(build(), std::invalid_argument);
}

TEST(GeneralizedReptationMove, LaunchTransfersBendingCenterAndRestoresTouchedRows)
{
    atv_test::montecarlo::MoverHarness h(10);
    auto& f = h.frame;
    initialize_polymer(f, {{29, 1, 1},
                           {0, 1, 1},
                           {1, 2, 1},
                           {2, 2, 1},
                           {3, 2, 1},
                           {0, 0, 1},
                           {1, 1, 1},
                           {2, 1, 1},
                           {3, 1, 1},
                           {4, 1, 1}});
    f.span(kAtom_num_bond)[4] = 0;
    for (int i : {1, 2, 3, 6, 7, 8})
        f.add_angle(i + 10, i + 11, i + 12, 3);
    cpu::mc::GeneralizedReptationMove move(1.);
    move.build({h.ctx, f});
    int transfers = 0;
    bool dimer = false;
    bool positive = false;
    bool negative = false;
    auto terminal_length2 = [](cpu::Frame& frame, int row) {
        const int neighbor = frame.meta.get(cpu::kTagIndex).at(frame.span(kAtom_special)(row, 0));
        auto delta = polymer_point(frame, row) - polymer_point(frame, neighbor);
        frame.box.min_image(delta.x(), delta.y(), delta.z());
        return delta.norm_squared();
    };
    for (int trial = 0; trial < 160; ++trial)
    {
        auto before = f;
        h.txn.clear();
        move.launch(h.launch());
        if (!h.txn.connectivity_changed())
            continue;
        ++transfers;
        ASSERT_LE(h.txn.size(), 7u);
        const int donor = h.txn.touched(0);
        const double log_ratio = 0.5 * (terminal_length2(f, donor) - terminal_length2(before, donor));
        EXPECT_NEAR(h.txn.require_log_proposal_ratio(), log_ratio, 1e-12);
        positive |= log_ratio > 0;
        negative |= log_ratio < 0;
        auto rebuilt = f;
        rebuilt.build_special_list();
        for (int i = 0; i < 10; ++i)
        {
            for (int j = 0; j < 3; ++j)
                ASSERT_EQ(f.span(kAtom_nspecial)(i, j), rebuilt.span(kAtom_nspecial)(i, j));
            for (int j = 0; j < rebuilt.span(kAtom_nspecial)(i, 2); ++j)
                EXPECT_EQ(f.span(kAtom_special)(i, j), rebuilt.span(kAtom_special)(i, j));
            dimer |= f.span(kAtom_nspecial)(i, 2) == 1;
            const bool center = f.span(kAtom_nspecial)(i, 0) == 2;
            ASSERT_EQ(f.span(kAtom_num_angle)[i], center);
            if (center)
            {
                EXPECT_EQ(f.span(kAtom_angle_type)(i, 0), 3);
                auto a = f.span(kAtom_angle_atom)(i, 0);
                auto b = f.span(kAtom_angle_atom)(i, 1);
                EXPECT_EQ(std::min(a, b), f.span(kAtom_special)(i, 0));
                EXPECT_EQ(std::max(a, b), f.span(kAtom_special)(i, 1));
            }
        }
        if (transfers % 2)
            continue;
        h.txn.rollback(f);
        for (int i = 0; i < 10; ++i)
        {
            EXPECT_EQ(f.span(kAtom_tag)[i], before.span(kAtom_tag)[i]);
            EXPECT_EQ((polymer_point(f, i) - polymer_point(before, i)).norm_squared(), 0);
            EXPECT_EQ(f.span(kAtom_num_bond)[i], before.span(kAtom_num_bond)[i]);
            EXPECT_EQ(f.span(kAtom_num_angle)[i], before.span(kAtom_num_angle)[i]);
            EXPECT_EQ(f.span(kAtom_angle_type)(i, 0), before.span(kAtom_angle_type)(i, 0));
            for (int j = 0; j < 2; ++j)
            {
                EXPECT_EQ(f.span(kAtom_angle_atom)(i, j), before.span(kAtom_angle_atom)(i, j));
                EXPECT_EQ(f.span(kAtom_bond_atom)(i, j), before.span(kAtom_bond_atom)(i, j));
            }
            for (int j = 0; j < 3; ++j)
            {
                EXPECT_EQ(f.span(kAtom_image)(i, j), before.span(kAtom_image)(i, j));
                EXPECT_EQ(f.span(kAtom_nspecial)(i, j), before.span(kAtom_nspecial)(i, j));
            }
            for (int j = 0; j < 6; ++j)
                EXPECT_EQ(f.span(kAtom_special)(i, j), before.span(kAtom_special)(i, j));
        }
    }
    EXPECT_GT(transfers, 10);
    EXPECT_TRUE(dimer);
    EXPECT_TRUE(positive && negative);
}

namespace
{
using atv_test::montecarlo::limit_for_angle;
using atv_test::montecarlo::MoverHarness;

void label_interphase(cpu::Frame& frame)
{
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    auto mask = frame.span(cpu::kAtomGroupMask);
    for (int i = 0; i < frame.nlocal(); ++i)
        mask[i] = i < 2 ? 1 : (i < frame.nlocal() - 2 ? 0 : 2);
}
} // namespace

// Cartesian distance elimination, SymPy 1.14.0, b8e7e3a61c7e:regressions/mc/metropolis/
// complete_closure/pins.jsonl, local. Six screw axes give D=(1+s-s^2)/(1+s^2).
TEST(InterphaseRotationMove, LaunchRecoversBothDirectedClosuresByTag)
{
    for (double s : {.125, -.125})
    {
        const std::vector<Vec3> points{{4, 4, 4}, {5, 4, 4}, {5, 5, 4 + s}, {6, 5, 4},
                                       {6, 6, 4}, {6, 6, 5}, {7, 6, 5},     {7, 7, 5}};
        MoverHarness h(8);
        initialize_polymer(h.frame, points);
        label_interphase(h.frame);
        const int forward = s > 0 ? 10 : 8;
        const int reverse = s > 0 ? 8 : 10;
        cpu::mc::InterphaseRotationMove move(limit_for_angle(h.rng, -2 * std::atan(s), forward, s > 0 ? 7 : 5));
        move.build({h.ctx, h.frame});
        const std::array<TagInt, 8> shuffled{18, 16, 14, 12, 17, 15, 13, 11};
        ASSERT_TRUE(h.frame.restore_import_order(shuffled.data(), 8));
        move.launch(h.launch());
        ASSERT_EQ(h.txn.size(), 4u);
        EXPECT_EQ(move.forward_count(), forward);
        EXPECT_EQ(move.reverse_count(), reverse);
        const auto log_ratio = move.log_proposal_ratio();
        ASSERT_TRUE(log_ratio);
        const double correction = std::exp(*log_ratio);
        EXPECT_NEAR(correction, s > 0 ? 71. / 44 : 44. / 71, 1e-9);
        EXPECT_NEAR(correction * reverse / forward, s > 0 ? 71. / 55 : 55. / 71, 1e-9);
        const std::array<TagInt, 8> ordered{11, 12, 13, 14, 15, 16, 17, 18};
        ASSERT_TRUE(h.frame.restore_import_order(ordered.data(), 8));
        atv_test::montecarlo::check_closed_backbone(h.frame, points, s, false);
    }
}

TEST(InterphaseRotationMove, MaxAngleReturnsConfiguredRadians)
{
    const cpu::mc::InterphaseRotationMove move(.35);
    EXPECT_EQ(move.max_angle(), .35);
}

TEST(InterphaseRotationMove, ConstructorRejectsInvalidAngularRange)
{
    for (double angle :
         {0., -1., 3.15, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(cpu::mc::InterphaseRotationMove{angle}, std::invalid_argument);
}

TEST(InterphaseRotationMove, BuildCountsLongSegmentsOnce)
{
    MoverHarness h(15);
    initialize_polymer(h.frame, std::vector<Vec3>(15));
    label_interphase(h.frame);
    auto mask = h.frame.span(cpu::kAtomGroupMask);
    mask[7] = mask[8] = 1;
    cpu::mc::InterphaseRotationMove move(.35);
    move.build({h.ctx, h.frame});
    EXPECT_EQ(move.loop_count(), 1);
    EXPECT_EQ(move.tie_count(), 1);
}

TEST(InterphaseRotationMove, BuildRejectsMissingAmbiguousAndUnanchoredLabels)
{
    MoverHarness h(8);
    initialize_polymer(h.frame, std::vector<Vec3>(8));
    cpu::mc::InterphaseRotationMove move(.35);
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    label_interphase(h.frame);
    auto mask = h.frame.span(cpu::kAtomGroupMask);
    for (int label : {0, 2, 3, -1})
    {
        mask[0] = label;
        EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    }
    mask[0] = mask[2] = 1;
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    std::fill_n(mask.data(), 8, 1);
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
}

TEST(InterphaseRotationMove, BuildRejectsRingsBranchesAndDuplicateBonds)
{
    for (int target : {18, 15, 12})
    {
        MoverHarness h(8);
        initialize_polymer(h.frame, std::vector<Vec3>(8));
        label_interphase(h.frame);
        h.frame.add_bond(11, target, 0);
        cpu::mc::InterphaseRotationMove move(.35);
        EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    }
}

TEST(InterphaseRotationMove, BuildRejectsInvalidBondCountsAndDuplicateTags)
{
    MoverHarness h(8);
    initialize_polymer(h.frame, std::vector<Vec3>(8));
    label_interphase(h.frame);
    cpu::mc::InterphaseRotationMove move(.35);
    h.frame.span(kAtom_num_bond)[0] = h.frame.span(kAtom_bond_atom).cols() + 1;
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::invalid_argument);
    h.frame.span(kAtom_num_bond)[0] = 1;
    h.frame.span(kAtom_tag)[1] = 11;
    EXPECT_THROW(move.build({h.ctx, h.frame}), std::runtime_error);
}

TEST(InterphaseRotationMove, LaunchRejectsChangedConnectivityOrPopulation)
{
    MoverHarness h(8);
    initialize_polymer(h.frame, std::vector<Vec3>(8));
    label_interphase(h.frame);
    cpu::mc::InterphaseRotationMove move(.35);
    move.build({h.ctx, h.frame});
    h.frame.span(kAtom_num_bond)[0] = 0;
    EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
    h.frame.set_nlocal(7);
    EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
}

TEST(InterphaseRotationMove, LaunchLeavesNoProposalForSingularOrEmptyClosure)
{
    // A planar zigzag is singular. On the regular branch a pi/2 rotation
    // gives |P2'-P6|^2 = 545/64 > (sqrt(129/64) + sqrt(2))^2 through P4.
    for (bool singular : {false, true})
    {
        MoverHarness h(8);
        std::vector<Vec3> p{{4, 4, 4}, {5, 4, 4}, {5, 5, 4.125}, {6, 5, 4}, {6, 6, 4}, {6, 6, 5}, {7, 6, 5}, {7, 7, 5}};
        if (singular)
        {
            for (int i = 1; i < 8; ++i)
                p[i] = p[i - 1] + (i % 2 == 1 ? Vec3::unit_x() : Vec3::unit_y());
        }
        initialize_polymer(h.frame, p);
        label_interphase(h.frame);
        cpu::mc::InterphaseRotationMove move(limit_for_angle(h.rng, std::numbers::pi / 2, 0, 0));
        move.build({h.ctx, h.frame});
        move.launch(h.launch());
        EXPECT_EQ(h.txn.verb(), cpu::mc::Transaction::Verb::None);
        EXPECT_FALSE(move.forward_count());
        EXPECT_FALSE(move.reverse_count());
        EXPECT_FALSE(move.log_proposal_ratio());
        for (int i = 0; i < 8; ++i)
            EXPECT_EQ((polymer_point(h.frame, i) - p[i]).norm(), 0.);
    }
}

// SymPy 1.14.0, same elimination as the local pin, record "images".
// At half-width 1.003 one root on each side violates the bond image.
TEST(InterphaseRotationMove, LaunchFiltersPeriodicRootsAndRestoresImages)
{
    MoverHarness h(8);
    const std::vector<Vec3> p{{.25, .25, 0},   {1.25, .25, 0},  {1.25, 1.25, .125}, {2.25, 1.25, 0},
                              {2.25, 2.25, 0}, {2.25, 2.25, 1}, {3.25, 2.25, 1},    {3.25, 3.25, 1}};
    initialize_polymer(h.frame, p);
    label_interphase(h.frame);
    h.frame.box = cpu::Box::cubic(2.006);
    for (int i = 0; i < 8; ++i)
    {
        auto v = p[i];
        h.frame.box.wrap_into(v.x(), v.y(), v.z(), &h.frame.span(kAtom_image)(i, 0));
        h.frame.span(kAtom_x)[i] = v.x();
        h.frame.span(kAtom_y)[i] = v.y();
    }
    const cpu::Frame before(h.frame);
    cpu::mc::InterphaseRotationMove move(limit_for_angle(h.rng, -2 * std::atan(.125), 9, 7));
    move.build({h.ctx, h.frame});
    move.launch(h.launch());
    ASSERT_EQ(move.forward_count(), 9);
    EXPECT_EQ(move.reverse_count(), 7);
    EXPECT_EQ(h.frame.span(kAtom_image)(2, 2), -1);
    EXPECT_NEAR(h.frame.span(kAtom_z)[2], 2.006 - .125, sizeof(StorageReal) == 8 ? 1e-10 : 1e-6);
    h.txn.rollback(h.frame);
    for (int i = 0; i < 8; ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(h.frame.span(key)[i], before.span(key)[i]);
        for (int j = 0; j < 3; ++j)
            EXPECT_EQ(h.frame.span(kAtom_image)(i, j), before.span(kAtom_image)(i, j));
    }
}

// Replay complete_closure/draws.cpp with seed 17. The second window is
// the local pin, with the first mobile bead itself serving as an anchor.
TEST(InterphaseRotationMove, LaunchShiftsTheWindowAlongALongerTie)
{
    MoverHarness h(9);
    const std::vector<Vec3> p{{4, 3, 4}, {4, 4, 4}, {5, 4, 4}, {5, 5, 4.125}, {6, 5, 4},
                              {6, 6, 4}, {6, 6, 5}, {7, 6, 5}, {7, 7, 5}};
    initialize_polymer(h.frame, p);
    label_interphase(h.frame);
    h.rng.seed(17);
    cpu::mc::InterphaseRotationMove move(.26231095886105216);
    move.build({h.ctx, h.frame});
    ASSERT_EQ(move.tie_count(), 1);
    move.launch(h.launch());
    ASSERT_EQ(h.txn.size(), 4u);
    EXPECT_EQ(move.forward_count(), 10);
    EXPECT_EQ(move.reverse_count(), 8);
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(h.txn.patch().span(kAtom_tag)[i], 14 + i);
    EXPECT_EQ((polymer_point(h.frame, 2) - p[2]).norm(), 0.);
    EXPECT_NEAR(h.frame.span(kAtom_z)[3], 3.875, 1e-10);
}
