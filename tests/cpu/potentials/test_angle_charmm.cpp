#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
class AngleCharmm : public ::testing::Test {
  protected:
    cpu::Frame f{3};
    cpu::Context ctx;
    void SetUp() override {
        f.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i == 0 ? 3 : 0;
            f.span(kAtom_y)[i] = i == 2 ? 4 : 0;
            f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.rebuild_tag_index(0, 3);
        f.add_angle(0, 1, 2, 0);
        f.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCharmm, ConstructorRejectsBadTables) {
    EXPECT_THROW(cpu::AngleCharmm({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCharmm({1}, {2}, {3}, {4, 5}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::AngleCharmm({1}, {2}, {NAN}, {4}), std::invalid_argument);
}

TEST_F(AngleCharmm, LaunchCombinesRightAngleAndEndpointSpring) {
    cpu::AngleCharmm angle({6}, {units::pi / 2 - 1}, {2.5}, {4});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 8.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 8.5);
    // Bend adds (0,4) and (3,0), endpoint forces are (-3,4) and (3,-4).
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], -4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 24);
}

TEST_F(AngleCharmm, LaunchKeepsLongEndpointImageAndRefreshesRows) {
    f.span(kAtom_x)[2] = 7;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleCharmm angle({0}, {0}, {1}, {5});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.span(kAtom_num_angle)[1] = 0;
    f.span(kAtom_num_angle)[0] = 1;
    f.span(kAtom_angle_atom)(0, 0) = 0;
    f.span(kAtom_angle_atom)(0, 1) = 2;
    f.span(kAtom_angle_type)(0, 0) = 0;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    angle.launch({ctx, f, 1, 0, true, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -12);
}

TEST_F(AngleCharmm, LaunchHandlesCoincidentEndpoints) {
    f.span(kAtom_x)[2] = 3;
    f.span(kAtom_y)[2] = 0;
    cpu::AngleCharmm angle({1}, {0}, {2}, {3});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 18);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(AngleCharmm, LaunchFloorsSineForPureBend) {
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = 0.0005;
    cpu::AngleCharmm angle({1}, {0}, {0}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.span(kAtom_fy)[0],
                (units::pi - std::atan(0.0005)) / (3 * std::hypot(1., 0.0005)),
                1e-11);
}

TEST_F(AngleCharmm, LaunchRejectsMissingEndpoint) {
    f.span(kAtom_angle_atom)(1, 0) = 42;
    cpu::AngleCharmm angle({1}, {1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleCharmm, LaunchRejectsUnknownTypeEvenWithZeroSprings) {
    f.span(kAtom_angle_type)(1, 0) = 1;
    cpu::AngleCharmm angle({0}, {0}, {0}, {0});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}
} // namespace
