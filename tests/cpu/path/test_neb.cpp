#include <gtest/gtest.h>

#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/replica/replica_set.h"

using namespace ATV;
using path::Phase;

namespace {
class NebCoupling : public testing::Test {
  protected:
    cpu::Frame initial{1};
    cpu::ReplicaSet band{initial, cpu::IdentityReplication({0., 1., 2., 3.})};
    cpu::Context ctx;
    cpu::path::NebCoupling coupling{2., true, 1};

    void SetUp() override {
        ctx.path.replicas = &band;
        for (int i = 0; i < 4; ++i) {
            auto& f = band.frame(i);
            f.span(kAtom_x)[0] = i < 2 ? i : i + 1;
            f.span(kAtom_fx)[0] = 3;
            f.span(kAtom_fy)[0] = 4;
            f.meta.get(kEnergy) = i == 2 ? 5 : i;
        }
        coupling.build({ctx, initial});
    }
};

TEST_F(NebCoupling, LaunchProjectsAndSpringsBeforeClimbing) {
    coupling.launch({ctx, initial, slot_of(Phase::couple), 0});
    EXPECT_EQ(coupling.climbing_image(), -1);
    for (int i : {0, 3}) {
        EXPECT_EQ(band.frame(i).span(kAtom_fx)[0], 0);
        EXPECT_EQ(band.frame(i).span(kAtom_fy)[0], 0);
    }
    EXPECT_DOUBLE_EQ(band.frame(1).span(kAtom_fx)[0], 2.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fx)[0], -2.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fy)[0], 4.);
}

TEST_F(NebCoupling, LaunchReflectsHighestInteriorWithoutSpring) {
    band.frame(3).meta.get(kEnergy) = 6;
    coupling.launch({ctx, initial, slot_of(Phase::couple), 1});
    EXPECT_EQ(coupling.climbing_image(), 2);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fx)[0], -3.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fy)[0], 4.);
}

TEST_F(NebCoupling, LaunchChoosesFirstTiedMaximum) {
    band.frame(1).meta.get(kEnergy) = 5;
    coupling.launch({ctx, initial, slot_of(Phase::couple), 1});
    EXPECT_EQ(coupling.climbing_image(), 1);
    EXPECT_DOUBLE_EQ(band.frame(1).span(kAtom_fx)[0], -3.);
    EXPECT_DOUBLE_EQ(band.frame(2).span(kAtom_fx)[0], -2.);
}

TEST_F(NebCoupling, LaunchWeightsBentTangentAtExtremum) {
    // Image 2 has incoming (2,0), outgoing (0,1) and gaps 4 and 2.
    // The weighted tangent is (1,1) before normalization.
    band.frame(3).span(kAtom_x)[0] = 3;
    band.frame(3).span(kAtom_y)[0] = 1;
    coupling.launch({ctx, initial, slot_of(Phase::couple), 1});
    EXPECT_NEAR(band.frame(2).span(kAtom_fx)[0], -4., 1e-14);
    EXPECT_NEAR(band.frame(2).span(kAtom_fy)[0], -3., 1e-14);
}

TEST(BandLBFGS, LaunchRequiresEveryInteriorNormBelowTolerance) {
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
} // namespace
