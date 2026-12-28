#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/potentials/angle_cosine_squared.h"

using namespace ATV;

namespace {
class AngleCosineSquared : public ::testing::Test {
  protected:
    cpu::Frame f{3};
    cpu::Context ctx;
    cpu::AngleCosineSquared angle{{0.5, 2.0}, {1.0, 0.0}};

    void SetUp() override {
        f.box = cpu::Box::cubic(10.);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i == 0 ? 9. : 0.;
            f.span(kAtom_y)[i] = i == 2 ? 2. : 0.;
            f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, 3);
        f.add_angle(0, 1, 2, 1);
        f.meta.get(kEnergy) = f.meta.get(kEnergyAngle) = 0;
        f.meta.get(kStress).fill(0.);
        angle.build({ctx, f});
    }
    void TearDown() override { angle.destroy({ctx, f}); }
};

TEST_F(AngleCosineSquared, ConstructorRejectsInvalidCoefficients) {
    EXPECT_THROW(cpu::AngleCosineSquared({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCosineSquared({1.}, {1., 2.}),
                 std::invalid_argument);
    EXPECT_THROW(cpu::AngleCosineSquared({NAN}, {1.}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleCosineSquared({1.}, {INFINITY}),
                 std::invalid_argument);
}

TEST_F(AngleCosineSquared, ProfileCategoryReportsBondedWork) {
    EXPECT_EQ(angle.profile_category(), ProfileCategory::bond);
}

TEST_F(AngleCosineSquared, RespaTermSelectsAngleLevel) {
    EXPECT_EQ(angle.respa_term(), ATV::md::RespaTerm::angle);
}

TEST_F(AngleCosineSquared, TrialInvariantReturnsTrue) {
    EXPECT_TRUE(angle.trial_invariant());
}

TEST_F(AngleCosineSquared, LaunchUsesPeriodicArmsAndSecondCoefficientPair) {
    // u=(-1,0,0), v=(0,2,0). dU/dcos = -4.
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(f.meta.get(kEnergy), 2.);
    EXPECT_EQ(f.meta.get(kEnergyAngle), 2.);
    const double fx[] = {0, 2, -2}, fy[] = {4, -4, 0};
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(f.span(kAtom_fx)[i], fx[i]);
        EXPECT_EQ(f.span(kAtom_fy)[i], fy[i]);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0.);
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(f.meta.get(kStress)[i], i == 3 ? -4. : 0.);
}

TEST_F(AngleCosineSquared, LaunchHonorsIndependentRequests) {
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_EQ(f.span(kAtom_fy)[0], 0.);
    EXPECT_EQ(f.meta.get(kStress)[3], -4.);
    angle.launch({ctx, f, 0, 0, true, false});
    EXPECT_EQ(f.span(kAtom_fy)[0], 4.);
    EXPECT_EQ(f.meta.get(kStress)[3], -4.);
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_EQ(f.meta.get(kEnergy), 6.);
}

TEST_F(AngleCosineSquared, LaunchIsRegularAtCollinearLimits) {
    for (double x : {2., 8.}) {
        f.span(kAtom_x)[2] = x;
        f.span(kAtom_y)[2] = 0.;
        f.meta.get(kEnergy) = 0;
        angle.launch({ctx, f, 0, 0, true, true});
        EXPECT_EQ(f.meta.get(kEnergy), x == 2. ? 8. : 0.);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(f.span(kAtom_fx)[i], 0.);
            EXPECT_EQ(f.span(kAtom_fy)[i], 0.);
        }
    }
    f.span(kAtom_x)[2] = 2.;
    f.span(kAtom_y)[2] = 1.e-5;
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_NEAR(f.span(kAtom_fy)[0], 4.e-5, 1.e-14);
}

TEST_F(AngleCosineSquared, LaunchRejectsCoincidentArm) {
    f.span(kAtom_x)[0] = 0.;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST_F(AngleCosineSquared, LaunchRejectsUnknownType) {
    f.span(kAtom_angle_type)(1, 0) = 2;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}
} // namespace

TEST_F(AngleCosineSquared, KReturnsStiffnessByType) {
    EXPECT_EQ(angle.K(), (std::vector<double>{0.5, 2.0}));
}

TEST_F(AngleCosineSquared, Theta0PreservesRadians) {
    EXPECT_EQ(angle.theta0(), (std::vector<double>{1.0, 0.0}));
}
