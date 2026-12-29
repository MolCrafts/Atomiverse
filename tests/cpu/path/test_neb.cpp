#include <gtest/gtest.h>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/replica/replica_set.h"

using namespace ATV;
using path::Phase;

namespace
{
class NebCoupling : public testing::Test
{
  public:
    cpu::Frame initial{1};
    cpu::ReplicaSet band{initial, cpu::IdentityReplication({0., 1., 2., 3.})};
    cpu::Context ctx;
    cpu::path::NebCoupling coupling{2., true, 1};

    void SetUp() override
    {
        ctx.path.replicas = &band;
        for (int i = 0; i < 4; ++i)
        {
            auto& f = band.frame(i);
            f.span(kAtom_x)[0] = i < 2 ? i : i + 1;
            f.span(kAtom_fx)[0] = 3;
            f.span(kAtom_fy)[0] = 4;
            f.meta.get(kEnergy) = i == 2 ? 5 : i;
        }
        coupling.build({ctx, initial});
    }
};

TEST_F(NebCoupling, LaunchProjectsAndSpringsBeforeClimbing)
{
    coupling.launch({ctx, initial, slot_of(Phase::couple), 0});
    EXPECT_EQ(coupling.climbing_image(), -1);
    for (int i : {0, 3})
    {
        EXPECT_EQ(band.frame(i).span(kAtom_fx)[0], 0);
        EXPECT_EQ(band.frame(i).span(kAtom_fy)[0], 0);
    }
    EXPECT_DOUBLE_EQ(band.frame(1).span(kAtom_fx)[0], 2.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fx)[0], -2.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fy)[0], 4.);
}

TEST_F(NebCoupling, LaunchWeightsBentTangentAtMaximum)
{
    // Henkelman and Jónsson, JCP 113, 9978 (2000). At image 2 the gaps
    // are 4 and 2. The higher neighbor is ahead, so the weighted tangent
    // is (2, 0)/2 + (0, 3). Spring force along it is 2*(3-2).
    band.frame(3).span(kAtom_x)[0] = 3;
    band.frame(3).span(kAtom_y)[0] = 3;
    coupling.launch({ctx, initial, slot_of(Phase::couple), 0});
    const double correction = 2 / std::sqrt(10.) - 15. / 10.;
    EXPECT_NEAR(band.frame(2).span(kAtom_fx)[0], 3 + correction, 1e-12);
    EXPECT_NEAR(band.frame(2).span(kAtom_fy)[0], 4 + 3 * correction, 1e-12);
}

TEST_F(NebCoupling, LaunchReflectsHighestInteriorWithoutSpring)
{
    band.frame(3).meta.get(kEnergy) = 6;
    coupling.launch({ctx, initial, slot_of(Phase::couple), 1});
    EXPECT_EQ(coupling.climbing_image(), 2);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fx)[0], -3.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fy)[0], 4.);
}

TEST(BandLBFGS, LaunchRequiresEveryInteriorNormBelowTolerance)
{
    cpu::Frame initial(1);
    cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., 1., 2., 3.}));
    cpu::Context ctx;
    ctx.path.replicas = &band;
    cpu::path::BandLBFGS optimizer(3, 0.05, 5.);
    optimizer.build({ctx, initial});
    band.frame(1).span(kAtom_fx)[0] = 3;
    band.frame(1).span(kAtom_fy)[0] = 4;
    optimizer.launch({ctx, initial, slot_of(Phase::search_direction), 0});
    optimizer.launch({ctx, initial, slot_of(Phase::convergence_check), 0});
    EXPECT_DOUBLE_EQ(optimizer.max_force(), 5.);
    EXPECT_DOUBLE_EQ(band.converged_fraction(), 0.75);
    EXPECT_NEAR(band.frame(1).span(kAtom_y)[0], 0.05, 1e-7);
}

TEST(BandLBFGS, LaunchAppliesSecantStepToLastInteriorCoordinate)
{
    cpu::Frame initial(1);
    cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., 1., 2., 3.}));
    cpu::Context ctx;
    ctx.path.replicas = &band;
    cpu::path::BandLBFGS optimizer(3, 1.);
    optimizer.build({ctx, initial});
    // E(z) = (z - 1.5)^2. The capped first step reaches z=1, then
    // s/y=1/2 in the only moving coordinate gives the exact minimum.
    auto& moving = band.frame(2);
    moving.span(kAtom_fz)[0] = 3.;
    optimizer.launch({ctx, initial, slot_of(Phase::search_direction), 0});
    EXPECT_DOUBLE_EQ(moving.span(kAtom_z)[0], 1.);
    moving.span(kAtom_fz)[0] = 1.;
    optimizer.launch({ctx, initial, slot_of(Phase::search_direction), 1});
    EXPECT_DOUBLE_EQ(moving.span(kAtom_z)[0], 1.5);
    for (int i : {0, 1, 3})
        EXPECT_DOUBLE_EQ(band.frame(i).span(kAtom_z)[0], 0.);
}
} // namespace

TEST_F(NebCoupling, LaunchRemovesReactionsBeforeProjectionAndOnFlatTriplets)
{
    initial = cpu::Frame(2);
    initial.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    initial.span(minimizer::kAtomFixed)[0] = 1;
    band = cpu::ReplicaSet(initial, cpu::IdentityReplication({0., .5, 1.}));
    // V=(x²-1)²+(y-x)²/2 at y=0: Fx=3x-4x³, Fy=x.
    for (int i = 0; i < 3; ++i)
    {
        const double x = .25 * (i + 1);
        band.frame(i).span(kAtom_x)[1] = x;
        band.frame(i).meta.get(kEnergy) = x * x * (x * x - 1.5);
    }
    coupling.build({ctx, initial});
    auto& mid = band.frame(1);
    for (int step : {0, 1, 2})
    {
        if (step == 2)
        {
            for (int i = 0; i < 3; ++i)
                band.frame(i).meta.get(kEnergy) = 0;
        }
        mid.span(kAtom_fy)[0] = .5;
        mid.span(kAtom_fx)[1] = 1;
        coupling.launch({ctx, initial, slot_of(Phase::couple), step});
        EXPECT_DOUBLE_EQ(mid.span(kAtom_fy)[0], 0);
        EXPECT_DOUBLE_EQ(mid.span(kAtom_fx)[1], step == 0 ? 0 : (step == 1 ? -1 : 1));
    }
}

TEST(BandLBFGS, LaunchIgnoresFixedForcesAndRebuildsMobileHistory)
{
    cpu::Frame initial(2);
    initial.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    cpu::Context ctx;
    cpu::path::BandLBFGS optimizer(3, .05, 3);
    cpu::path::NebCoupling coupling(2);
    for (int lock : {0, 1})
    {
        int free_row = 1 - lock;
        initial.span(minimizer::kAtomFixed)[lock] = 1;
        initial.span(minimizer::kAtomFixed)[free_row] = 0;
        cpu::ReplicaSet band(initial, cpu::IdentityReplication({0., .5, 1.}));
        ctx.path.replicas = &band;
        auto& mid = band.frame(1);
        mid.span(kAtom_fx)[lock] = 1e20;
        mid.span(kAtom_fx)[free_row] = 2;
        optimizer.build({ctx, initial});
        optimizer.launch({ctx, initial, slot_of(Phase::search_direction), 0});
        optimizer.launch({ctx, initial, slot_of(Phase::convergence_check), 0});
        EXPECT_DOUBLE_EQ(optimizer.max_force(), 2);
        EXPECT_DOUBLE_EQ(band.converged_fraction(), 1.);
        EXPECT_NEAR(mid.span(kAtom_x)[free_row], .05, 1e-7);
        EXPECT_EQ(mid.span(kAtom_x)[lock], 0);
        band.frame(2).span(kAtom_x)[lock] = 1;
        EXPECT_THROW(optimizer.build({ctx, initial}), std::invalid_argument);
        EXPECT_THROW(coupling.build({ctx, initial}), std::invalid_argument);
    }
}
