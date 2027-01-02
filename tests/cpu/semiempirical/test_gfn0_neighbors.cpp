/// @file tests/cpu/semiempirical/test_gfn0_neighbors.cpp
/// @brief GFN0 list coverage, image handling and private QM models.

#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRequiresEveryMolecularPartnerBeyondTheCoordinationCutoff)
{
    auto f = qm::make_h2(25.);
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 method;
    method.build({ctx, f});
    for (bool forces : {false, true})
    {
        qm::expect_throw_has<std::invalid_argument>([&] { method.launch({ctx, f, 0, 0, forces}); },
                                                    {"NeighborList", "entire molecule"});
    }
}

TEST(GFN0, LaunchRetainsDispersionBeyondOrbitalOverlap)
{
    auto f = qm::make_h2(25.0);
    f.box = {};
    cpu::FramePairs pairs(f, 26., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 method;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    // At 47 bohr even diffuse H overlaps vanish, inside the 60 bohr D4 cutoff.
    EXPECT_GT(f.span(kAtom_fx)[0], 0);
    EXPECT_LT(f.span(kAtom_fx)[1], 0);
}

TEST(GFN0, BuildRequiresFullCoverageIndependentOfSkin)
{
    auto f = qm::make_water();
    cpu::Context bare;
    GFN0 method;
    EXPECT_DOUBLE_EQ(method.neighbor_cutoff(), 40. * units::kBohrInAngstrom);
    EXPECT_EQ(method.as_neighbor_consumer()->neighbor_list_mode(), cpu::NeighborListMode::Full);
    EXPECT_THROW(method.build({bare, f}), std::invalid_argument);
    cpu::FramePairs half(f, 22., cpu::NeighborListMode::Half);
    EXPECT_THROW(method.build({half.context().runtime, f}), std::invalid_argument);
    cpu::Evaluate missing;
    missing.set_evaluator_ref(method);
    EXPECT_THROW(missing.build(), std::runtime_error);

    cpu::Evaluate short_list;
    short_list.set_units("metal");
    short_list.set_neighbor(cpu::NeighborList<>{20., 5.});
    short_list.set_evaluator_ref(method);
    qm::expect_throw_has<std::runtime_error>(
        [&] {
            short_list.build();
            short_list.run(f);
        },
        {"cutoff"});
}

TEST(GFN0, LaunchRejectsBrokenViewsAndDropsResults)
{
    auto f = qm::make_water();
    f.box = {};
    GFN0 method;
    cpu::NeighborList<> provider(method.neighbor_cutoff(), .3);
    cpu::FramePairs pairs(f, provider);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, f});
    const auto* full = ctx.md.full_pair_list;
    ASSERT_NE(full, nullptr);
    method.launch({ctx, f, 0, 0, false});
    ASSERT_EQ(method.last_charges().size(), 3u);
    ctx.md.full_pair_list = nullptr;
    ctx.md.pair_list = full;
    EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
    ctx.md.pair_list = nullptr;
    ctx.md.full_pair_list = full;
    ctx.md.neighbor_skin = 0.;
    EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
    ctx.md.neighbor_skin = 5.;
    auto rejects = [&](auto corrupt) {
        auto view = *full;
        corrupt(view);
        ctx.md.full_pair_list = &view;
        EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
        ctx.md.full_pair_list = full;
    };
    rejects([](auto& list) { list.cutoff = 20.; });
    rejects([](auto& list) { list.cutoff = std::numeric_limits<double>::infinity(); });
    rejects([](auto& list) { list.cutoff = std::numeric_limits<double>::quiet_NaN(); });
    rejects([](auto& list) { --list.inum; });
    rejects([](auto& list) { --list.n_rows; });
    rejects([](auto& list) { list.ilist[0] = list.ilist[1]; });
    rejects([](auto& list) { list.firstneigh[0] = -1; });
    rejects([](auto& list) { list.numneigh[1] = std::numeric_limits<int>::max(); });
    rejects([](auto& list) { list.neighbors.clear(); });
    rejects([](auto& list) { --list.numneigh[0]; });
    rejects([](auto& list) { list.neighbors[0] = list.neighbors[1]; });
    rejects([](auto& list) { list.neighbors[0] = 3; });
    f.grow(4);
    f.set_nghost(1);
    int owner[] = {0, 1, 2, 3};
    ctx.md.image_owner = owner;
    ctx.md.image_owner_rows = 3;
    rejects([](auto& list) { list.neighbors[0] = 3; });
    ctx.md.image_owner_rows = 4;
    rejects([](auto& list) { list.neighbors[0] = 3; });
    owner[3] = 1;
    method.launch({ctx, f});
    EXPECT_NEAR(method.last_charges()[0], -.70179664, 1.e-7);
}

TEST(GFN0, LaunchFollowsTagsAfterPermutingSpeciesAndRebuilding)
{
    auto f = qm::make_stretched_water();
    f.box = {};
    cpu::FramePairs original(f, 22., cpu::NeighborListMode::Full);
    GFN0 method;
    method.build({original.context().runtime, f});
    method.launch({original.context().runtime, f});
    const auto reference = f;
    const double energy = method.last_energy();
    const TagInt order[] = {3, 1, 2};
    ASSERT_TRUE(f.restore_import_order(order, 3));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(key).data(), 3, 0.);
    cpu::FramePairs moved(f, 22., cpu::NeighborListMode::Full);
    for (bool forces : {false, true})
    {
        method.launch({moved.context().runtime, f, 0, 1, forces});
        EXPECT_NEAR(method.last_energy(), energy, 1.e-9);
        ASSERT_EQ(method.last_charges().size(), 3u);
        for (int i = 0; i < 3; ++i)
        {
            const int old = static_cast<int>(f.span(kAtom_tag)[i]) - 1;
            EXPECT_EQ(f.span(kAtom_atomic_number)[i], reference.span(kAtom_atomic_number)[old]);
            EXPECT_NEAR(method.last_charges()[i], reference.span(kAtom_charge)[old], 1.e-10);
            EXPECT_NEAR(f.span(kAtom_charge)[i], method.last_charges()[i], 1.e-10);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(f.span(key)[i], forces ? reference.span(key)[old] : 0., 1.e-8);
        }
    }
}

TEST(GFN0, LaunchUsesProviderLengthsAcrossTheCellFace)
{
    auto water = qm::make_water();
    units::annotate(water, "metal");
    auto nano = units::convert(water, "nano");
    GFN0 method;
    cpu::Evaluate eval;
    eval.set_units("nano");
    cpu::NeighborList<> list(2.2, .03);
    list.forbid_row_reordering();
    eval.set_neighbor_ref(list);
    eval.set_evaluator_ref(method);
    eval.build();
    eval.run(nano);
    const auto result = units::convert(nano, "metal");
    EXPECT_NEAR(result.meta.get(kEnergy), -4.366816418333 * units::kHartreeInEv, 1.e-4);
    EXPECT_NEAR(result.span(kAtom_fx)[0], .01787203357, 1.e-3);
    EXPECT_NEAR(result.span(kAtom_charge)[0], -.70179664, 1.e-7);
}

TEST(GFN0, EvaluateRefreshesThePrivateModelWithAShortParentList)
{
    auto parent = qm::make_ch4();
    cpu::FramePairs mm(parent, 2., cpu::NeighborListMode::Half);
    auto& ctx = mm.context().runtime;
    auto region = qm::make_h2(25.);
    region.box = {};
    GFN0 method;
    method.prepare({ctx, region});
    method.evaluate({ctx, region, 0, 0, false});
    region = qm::make_h2();
    region.box = {};
    method.evaluate({ctx, region});
    auto alone = qm::make_h2();
    GFN0 reference;
    reference.calc_forces(alone);
    EXPECT_NEAR(method.last_energy(), reference.last_energy(), 1.e-9);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(region.span(kAtom_fx)[i], alone.span(kAtom_fx)[i], 1.e-8);
        EXPECT_NEAR(region.span(kAtom_charge)[i], alone.span(kAtom_charge)[i], 1.e-9);
    }
}
