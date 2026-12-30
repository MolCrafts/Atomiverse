#include <gtest/gtest.h>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/nuclear_site_evaluator.h"

using namespace ATV;

TEST(NuclearSiteEvaluator, EvaluateAccumulatesOppositeOrderedForces)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 2;
    cpu::NuclearSiteEvaluator engine;
    engine.embedding_sites(2) = {{2, 0, 0, 0.5}, {0, 1, 0, -0.5}};
    engine.prepare({ctx, f});
    engine.evaluate({ctx, f, 0, 0, true, false});
    constexpr double k = units::kHartreeInEv * units::kBohrInAngstrom;
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -k / 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -k / 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], k);
    const auto& site = engine.embedding_site_forces();
    ASSERT_EQ(site.size(), 2u);
    EXPECT_DOUBLE_EQ(site[0].fx, k / 4);
    EXPECT_DOUBLE_EQ(site[1].fy, -k);
}

TEST(NuclearSiteEvaluator, EvaluateRejectsCoincidentSite)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    cpu::NuclearSiteEvaluator engine;
    engine.embedding_sites(1) = {{0, 0, 0, 1}};
    engine.prepare({ctx, f});
    EXPECT_THROW(engine.evaluate({ctx, f, 0, 0, false, false}), std::invalid_argument);
}

TEST(NuclearSiteEvaluator, SetSiteSelfEnergyRejectsSitePairs)
{
    cpu::NuclearSiteEvaluator engine;
    EXPECT_THROW(engine.set_site_self_energy(true), std::invalid_argument);
}

TEST(NuclearSiteEvaluator, EvaluatePublishesNuclearChargesWithoutForces)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 8;
    cpu::NuclearSiteEvaluator engine;
    engine.prepare({ctx, f});
    engine.evaluate({ctx, f, 0, 0, false, false});
    const auto charges = std::as_const(f).span(kAtom_charge);
    EXPECT_EQ(charges[0], 1);
    EXPECT_EQ(charges[1], 8);
}
