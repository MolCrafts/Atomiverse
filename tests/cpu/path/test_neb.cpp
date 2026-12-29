#include <gtest/gtest.h>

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
