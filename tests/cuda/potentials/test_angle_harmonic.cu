/// @file tests/cuda/potentials/test_angle_harmonic.cu
/// @brief Unit tests of `cuda::AngleHarmonic` (cuda/potentials/angle_harmonic.cuh):
///        per-type coefficient upload against analytic forces and the angle
///        energy term against the same-settings CPU style.
#include <cmath>
#include <gtest/gtest.h>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "cuda/potentials/energy_term_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;

namespace {

// Two normalized arms and angular derivatives propagate rounding at the
// 20 Å box scale.
constexpr double kTolerance =
    atv_test::tolerance<ATV::cuda::force_t>(1e-11, 16 * 20);

const std::vector<double> kAngleK = {1.4, 0.8};
const std::vector<double> kTheta0 = {1.9, 2.3}; // rad

void initialize(cpu::Frame& frame) {
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_mass)[i] = 1;
    }
    frame.box = cpu::Box::cubic(20.0);
    frame.rebuild_tag_index(0, frame.nlocal());
}

// Component-author test harness: no Driver, MD step, or force-field solve.
struct DeviceInput {
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    explicit DeviceInput(const cpu::Frame& source)
        : frame(cpu::to_cuda(source)) {
        for (int d = 0; d < 3; ++d) {
            context.host_box.cell[4 * d] = 20;
            context.host_box.inv_l[d] = 1.0 / 20.0;
            context.host_box.half_l[d] = 10;
        }
    }
    ~DeviceInput() { ATV::cuda::destroy(frame); }
};

} // namespace

TEST(AngleHarmonic, BuildUploadsEveryTypeInWorkPrecision) {
    cpu::Frame host(6);
    initialize(host);
    const double x[] = {1, 0, 0, 7, 5, 5};
    const double y[] = {0, 0, 1, 0, 0, 0.5};
    for (int i = 0; i < 6; ++i) {
        host.span(kAtom_x)[i] = x[i];
        host.span(kAtom_y)[i] = y[i];
    }
    host.add_angle(0, 1, 2, 0);
    host.add_angle(3, 4, 5, 1);
    DeviceInput input(host);
    ATV::cuda::AngleHarmonic angle({1.75, 4.5}, {1.1, 2.2});
    ATV::cuda::BuildContext build{input.context, input.frame};
    angle.build(build);
    angle.launch({input.context, input.frame, 0, 0});
    ATV::cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});

    const double d0 = units::pi / 2 - 1.1, d1 = units::pi / 2 - 2.2;
    EXPECT_NEAR(host.meta.get(kEnergy), 1.75 * d0 * d0 + 4.5 * d1 * d1,
                kTolerance);
    const double g0 = 2 * 1.75 * d0, g1 = 2 * 4.5 * d1;
    const double expected_x[] = {0, -g0, g0, 0, -2 * g1, 2 * g1};
    const double expected_y[] = {g0, -g0, 0, g1 / 2, -g1 / 2, 0};
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(host.span(kAtom_fx)[i], expected_x[i], kTolerance);
        EXPECT_NEAR(host.span(kAtom_fy)[i], expected_y[i], kTolerance);
        EXPECT_NEAR(host.span(kAtom_fz)[i], 0.0, kTolerance);
    }
}

TEST(AngleHarmonic, LaunchReportsEnergyInAngleTermLikeCpu) {
    atv_test::potentials::expect_bonded_term(
        cpu::AngleHarmonic(kAngleK, kTheta0),
        cuda::AngleHarmonic(kAngleK, kTheta0), kEnergyAngle);
}

TEST(AngleHarmonic, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(cuda::AngleHarmonic({}, {}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleHarmonic({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleHarmonic({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleHarmonic({1}, {INFINITY}), std::invalid_argument);
}

TEST(AngleHarmonic, LaunchRegularizesNearlyStraightBend) {
    cpu::Frame host(3);
    initialize(host);
    host.span(kAtom_x)[0] = -1;
    host.span(kAtom_x)[2] = 1;
    host.span(kAtom_y)[2] = 0.0005;
    host.add_angle(0, 1, 2, 0);
    DeviceInput input(host);
    cuda::AngleHarmonic angle({1}, {2});
    angle.build({input.context, input.frame});
    angle.launch({input.context, input.frame, 0, 0});
    cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});

    const double tilt = std::atan(0.0005);
    const double delta = units::pi - tilt - 2;
    // acos near -1 amplifies cosine roundoff by 1/sin(tilt).
    constexpr double tol =
        atv_test::tolerance<cuda::force_t>(1e-10, 4 / 0.0005);
    EXPECT_NEAR(host.span(kAtom_fy)[0], 2 * delta * std::sin(tilt) / 0.001,
                tol);
}
