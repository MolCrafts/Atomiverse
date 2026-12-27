/// @file tests/cpu/potentials/test_improper_harmonic.cpp
/// @brief Unit tests of `cpu::ImproperHarmonic`
///        (cpu/potentials/improper_harmonic.h): closed-form energy, parameter
///        validation, force balance and the finite-difference force check
///        shared with the other bonded styles (`bonded_fd_helpers.h`).

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"

#include "cpu/potentials/bonded_fd_helpers.h"

using namespace ATV;

namespace {

/// Orthogonal bonds → χ = π/2.
cpu::Frame make_right_angle_improper() {
    cpu::Frame frame(4);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 1.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    frame.span(ATV::kAtom_x)[2] = 1.0;
    frame.span(ATV::kAtom_y)[2] = 1.0;
    frame.span(ATV::kAtom_z)[2] = 0.0;
    frame.span(ATV::kAtom_x)[3] = 1.0;
    frame.span(ATV::kAtom_y)[3] = 1.0;
    frame.span(ATV::kAtom_z)[3] = 1.0;
    for (int i = 0; i < 4; ++i) {
        frame.span(ATV::kAtom_mass)[i] = 12.0;
        frame.span(ATV::kAtom_type)[i] = 0;
    }
    frame.box = cpu::Box::cubic(40.0);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_improper(0, 1, 2, 3, 0);
    return frame;
}

double eval_energy(cpu::Frame& frame, cpu::ImproperHarmonic& pot) {
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    frame.meta.get(ATV::kEnergy) = 0;
    frame.meta.get(ATV::kEnergyImproper) = 0;
    cpu::Context ctx;
    pot.build({ctx, frame});
    pot.launch({ctx, frame, 0, 0});
    pot.destroy({ctx, frame});
    return frame.meta.get(ATV::kEnergy);
}

} // namespace

TEST(ImproperHarmonic, LaunchMatchesClosedFormEnergyAtRightAngle) {
    // χ = π/2. V = K (χ − χ0)²
    // χ0 = π/2 → V = 0
    // χ0 = 0 → V = K (π/2)²
    constexpr double K = 0.4;
    auto f0 = make_right_angle_improper();
    cpu::ImproperHarmonic p0({K}, {M_PI / 2.0});
    EXPECT_NEAR(eval_energy(f0, p0), 0.0, 1e-12);

    auto f1 = make_right_angle_improper();
    cpu::ImproperHarmonic p1({K}, {0.0});
    const double want = K * (M_PI / 2.0) * (M_PI / 2.0);
    EXPECT_NEAR(eval_energy(f1, p1), want, 1e-12);
    EXPECT_NEAR(f1.meta.get(ATV::kEnergyImproper), want, 1e-12);
}

TEST(ImproperHarmonic, ConstructorRejectsBadParams) {
    EXPECT_THROW(cpu::ImproperHarmonic({}, {0.0}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperHarmonic({1.0}, {0.0, 1.0}),
                 std::invalid_argument);
}

TEST(ImproperHarmonic, LaunchRejectsMissingType) {
    auto frame = make_right_angle_improper();
    frame.span(kAtom_improper_type)(1, 0) = 1;
    cpu::ImproperHarmonic pot({0.4}, {0.0});
    EXPECT_THROW(eval_energy(frame, pot), std::runtime_error);
}

TEST(ImproperHarmonic, LaunchForcesSumToZero) {
    auto frame = make_right_angle_improper();
    frame.span(ATV::kAtom_x)[3] = 1.15;
    frame.span(ATV::kAtom_y)[3] = 0.85;
    frame.span(ATV::kAtom_z)[3] = 0.95;

    cpu::ImproperHarmonic pot({0.5}, {0.0});
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    frame.meta.get(ATV::kEnergy) = 0;
    cpu::Context ctx;
    pot.build({ctx, frame});
    pot.launch({ctx, frame, 0, 0});
    pot.destroy({ctx, frame});

    double fx = 0, fy = 0, fz = 0;
    for (int i = 0; i < frame.nlocal(); ++i) {
        fx += frame.span(ATV::kAtom_fx)[i];
        fy += frame.span(ATV::kAtom_fy)[i];
        fz += frame.span(ATV::kAtom_fz)[i];
    }
    EXPECT_NEAR(fx, 0.0, 1e-10);
    EXPECT_NEAR(fy, 0.0, 1e-10);
    EXPECT_NEAR(fz, 0.0, 1e-10);
    EXPECT_GT(std::abs(frame.meta.get(ATV::kEnergy)), 1e-12);
}

TEST(ImproperHarmonic, LaunchForceMatchesEnergyGradient) {
    atv_test::potentials::expect_force_matches_energy_gradient(
        "cpu::ImproperHarmonic",
        [] { return cpu::ImproperHarmonic({0.3}, {0.0}); }, 1e-6);
}

TEST(ImproperHarmonic, ProfileCategoryIsBond) {
    EXPECT_EQ(cpu::ImproperHarmonic({1.0}, {0.0}).profile_category(),
              ProfileCategory::bond);
}

TEST(ImproperHarmonic, LaunchPreservesSignedTorqueAtAndAcrossPlanarity) {
    for (double chi : {-2.5, -1e-12, 0.0, 1e-12, 2.5}) {
        const double c = std::cos(chi), s = std::sin(chi);
        for (double target : {-1.0, 1.0}) {
            for (int order : {0, 1, 2}) {
                SCOPED_TRACE(::testing::Message()
                             << chi << ", " << target << ", " << order);
                cpu::Frame frame(4);
                frame.box = cpu::Box::cubic(20);
                const int tags[] = {2, 0, 3, 1};
                const double xyz[][3] = {
                    {0, 1, 0}, {0, 0, 0}, {1, 0, 0}, {1, c, s}};
                for (int i = 0; i < 4; ++i) {
                    frame.span(kAtom_tag)[i] = tags[i];
                    frame.span(kAtom_x)[i] = xyz[tags[i]][0];
                    frame.span(kAtom_y)[i] = xyz[tags[i]][1];
                    frame.span(kAtom_z)[i] = xyz[tags[i]][2];
                }
                frame.clear_tag_index();
                frame.rebuild_tag_index(0, 4);
                if (order == 0)
                    frame.add_improper(0, 1, 2, 3, 1);
                else if (order == 1)
                    frame.add_improper(3, 2, 1, 0, 1);
                else
                    frame.add_improper(3, 1, 2, 0, 1);
                // Only the endpoint exchange reverses the angle and its gradient.
                const double sign = order == 2 ? -1 : 1;
                const double delta = sign * chi - target, d = sign * 2 * delta;
                cpu::ImproperHarmonic style({0, 1}, {0, target});
                EXPECT_NEAR(eval_energy(frame, style), delta * delta, 1e-13);
                EXPECT_NEAR(frame.meta.get(kEnergyImproper), delta * delta,
                            1e-13);
                const double force[][3] = {{0, 0, d},
                                           {0, 0, -d},
                                           {0, -d * s, d * c},
                                           {0, d * s, -d * c}};
                for (int i = 0; i < 4; ++i) {
                    EXPECT_NEAR(frame.span(kAtom_fx)[i], force[tags[i]][0],
                                1e-13);
                    EXPECT_NEAR(frame.span(kAtom_fy)[i], force[tags[i]][1],
                                1e-13);
                    EXPECT_NEAR(frame.span(kAtom_fz)[i], force[tags[i]][2],
                                1e-13);
                }
                const double virial[] = {0, d * c * s, -d * s * c,
                                         0, 0,         d * s * s};
                for (int i = 0; i < 6; ++i)
                    EXPECT_NEAR(frame.meta.get(kStress)[i], virial[i], 1e-13);
            }
        }
    }
}
