#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
class AngleFourier : public ::testing::Test {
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

TEST_F(AngleFourier, ConstructorRejectsBadTables) {
    EXPECT_THROW(cpu::AngleFourier({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourier({1}, {2}, {3}, {4, 5}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourier({1}, {2}, {NAN}, {4}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::AngleFourier({1}, {INFINITY}, {0}, {0}),
                 std::invalid_argument);
}

TEST_F(AngleFourier, RowsPreserveTypeOrderAndSignedCoefficients) {
    const cpu::AngleFourier angle({0, 2}, {3, -4}, {-5, 6}, {7, -8});
    const auto& rows = angle.rows();
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_DOUBLE_EQ(rows[0].scale, 0);
    EXPECT_DOUBLE_EQ(rows[1].scale, 2);
    EXPECT_DOUBLE_EQ(rows[1].c0, -4);
    EXPECT_DOUBLE_EQ(rows[1].c1, 6);
    EXPECT_DOUBLE_EQ(rows[1].c2, -8);
}

TEST_F(AngleFourier, LaunchBalancesRightAngleForces) {
    cpu::AngleFourier angle({2}, {3}, {6}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -12);
}

TEST_F(AngleFourier, LaunchUsesPeriodicLegsForVirialOnly) {
    f.span(kAtom_x)[0] = 7;
    cpu::AngleFourier angle({-2}, {0}, {6}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], -12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
}

TEST_F(AngleFourier, LaunchRefreshesCenterForEnergyOnly) {
    cpu::AngleFourier angle({1}, {0}, {1}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    std::swap(f.span(kAtom_tag)[0], f.span(kAtom_tag)[1]);
    f.span(kAtom_num_angle)[1] = 0;
    f.span(kAtom_num_angle)[0] = 1;
    f.span(kAtom_angle_atom)(0, 0) = 0;
    f.span(kAtom_angle_atom)(0, 1) = 2;
    f.span(kAtom_angle_type)(0, 0) = 0;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    angle.launch({ctx, f, 1, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0.6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
}

TEST_F(AngleFourier, LaunchDifferentiatesSecondHarmonicNearStraight) {
    f.span(kAtom_x)[2] = -1;
    f.span(kAtom_y)[2] = 0.0005;
    cpu::AngleFourier angle({3}, {0}, {0}, {1});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, false});
    EXPECT_NEAR(f.span(kAtom_fy)[0], 0.002 / (1 + 0.0005 * 0.0005), 1e-10);
}

TEST_F(AngleFourier, LaunchConstantOnlyLeavesForcesZero) {
    cpu::AngleFourier angle({2}, {-3}, {0}, {0});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), -6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
}

TEST_F(AngleFourier, LaunchRejectsPeriodicCoincidenceOnEitherLeg) {
    cpu::AngleFourier angle({2}, {3}, {6}, {1});
    angle.build({ctx, f});
    f.span(kAtom_x)[0] = 10;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0, false, false}),
                 std::runtime_error);

    f.span(kAtom_x)[0] = 3;
    f.span(kAtom_y)[2] = -10;
    EXPECT_THROW(angle.launch({ctx, f, 1, 0, true, true}), std::runtime_error);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[2], 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
}

TEST_F(AngleFourier, LaunchRejectsMissingEndpoint) {
    f.span(kAtom_angle_atom)(1, 0) = 42;
    cpu::AngleFourier angle({1}, {1}, {1}, {1});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleFourier, LaunchRejectsUnknownTypeEvenWithZeroScale) {
    f.span(kAtom_angle_type)(1, 0) = 1;
    cpu::AngleFourier angle({0}, {0}, {0}, {0});
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}
} // namespace
