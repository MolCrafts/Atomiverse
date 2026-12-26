/// @file tests/cuda/potentials/test_angle_cosine.cu
/// @brief Unit tests of `cuda::AngleCosine` (cuda/potentials/angle_cosine.cuh):
///        energy, forces and virial against the analytic energy and the
///        same-settings CPU AngleCosine, the angle energy term, the
///        energy/virial request gate, and table validation.
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "cuda/potentials/energy_term_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;

namespace {

constexpr double kBox = 30.0;
// Four vector operations per component round coordinates at the box scale.
constexpr double kTolerance =
    atv_test::tolerance<ATV::cuda::force_t>(1e-11, 12 * kBox);

// Three angles (60°, 120°, 150° at distinct arm lengths), two types, the
// third one wrapped across the periodic boundary so min-image is exercised.
cpu::Frame angles_frame() {
    constexpr int n = 9;
    cpu::Frame f(n);
    const double deg[3] = {60.0, 120.0, 150.0};
    const double r1[3] = {1.0, 1.2, 0.9};
    const double r2[3] = {1.1, 0.8, 1.3};
    const double cx[3] = {5.0, 15.0, 29.6};
    for (int a = 0; a < 3; ++a) {
        const double th = deg[a] * units::pi / 180.0;
        const double c[3] = {cx[a], 4.0 + a, 6.0};
        const double pi[3] = {c[0] + r1[a], c[1], c[2]};
        const double pk[3] = {c[0] + r2[a] * std::cos(th),
                              c[1] + r2[a] * std::sin(th) * 0.6,
                              c[2] + r2[a] * std::sin(th) * 0.8};
        const double* rows[3] = {pi, c, pk};
        for (int m = 0; m < 3; ++m) {
            const int row = 3 * a + m;
            // Wrap into [0, L): the third tuple straddles x = L.
            f.span(kAtom_x)[row] = std::fmod(rows[m][0] + kBox, kBox);
            f.span(kAtom_y)[row] = rows[m][1];
            f.span(kAtom_z)[row] = rows[m][2];
        }
    }
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(kBox);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    f.add_angle(0, 1, 2, 0);
    f.add_angle(3, 4, 5, 1);
    f.add_angle(6, 7, 8, 1);
    f.meta.get(kEnergy) = 0;
    f.meta.get(kStress).fill(0);
    return f;
}

struct DeviceInput {
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    explicit DeviceInput(const cpu::Frame& source)
        : frame(cpu::to_cuda(source)) {
        ATV::cuda::geom_t cell[9] = {kBox, 0, 0, 0, kBox, 0, 0, 0, kBox};
        context.host_box.assign_cell(cell);
    }
    ~DeviceInput() { ATV::cuda::destroy(frame); }
};

} // namespace

TEST(AngleCosine, LaunchMatchesAnalyticEnergyAndCpuForcesAndVirial) {
    const std::vector<double> K = {0.3, 1.7};
    cpu::Frame cpu_frame = angles_frame();
    cpu::Context cpu_ctx;
    cpu::AngleCosine cpu_angle(K);
    cpu_angle.build({cpu_ctx, cpu_frame});
    cpu_angle.launch({cpu_ctx, cpu_frame, 0, 0, true, true});
    cpu_angle.destroy({cpu_ctx, cpu_frame});

    cpu::Frame host = angles_frame();
    DeviceInput input(host);
    ATV::cuda::AngleCosine angle(K);
    ATV::cuda::BuildContext build{input.context, input.frame};
    angle.build(build);
    angle.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});

    const double deg[3] = {60.0, 120.0, 150.0};
    const double analytic = K[0] * (1 + std::cos(deg[0] * units::pi / 180))
                            + K[1] * (1 + std::cos(deg[1] * units::pi / 180))
                            + K[1] * (1 + std::cos(deg[2] * units::pi / 180));
    EXPECT_NEAR(host.meta.get(kEnergy), analytic, kTolerance);
    EXPECT_NEAR(cpu_frame.meta.get(kEnergy), analytic, 1e-13);
    for (int i = 0; i < host.nlocal(); ++i) {
        EXPECT_NEAR(host.span(kAtom_fx)[i], cpu_frame.span(kAtom_fx)[i],
                    kTolerance)
            << "row " << i;
        EXPECT_NEAR(host.span(kAtom_fy)[i], cpu_frame.span(kAtom_fy)[i],
                    kTolerance)
            << "row " << i;
        EXPECT_NEAR(host.span(kAtom_fz)[i], cpu_frame.span(kAtom_fz)[i],
                    kTolerance)
            << "row " << i;
    }
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(host.meta.get(kStress)[c], cpu_frame.meta.get(kStress)[c],
                    kTolerance)
            << "virial component " << c;
    // Not a vacuous comparison: the CPU forces and virial are non-zero. The
    // end-atom force is normal to its bond (here along x), so test y.
    EXPECT_GT(std::abs(cpu_frame.span(kAtom_fy)[0]), 1e-3);
    EXPECT_GT(std::abs(cpu_frame.meta.get(kStress)[0]), 1e-3);
}

#if defined(ATV_CUDA_PRECISION_DOUBLE)
TEST(AngleCosine, LaunchPreservesSmallCenterForceAfterCancellation) {
    // Opposing end forces leave a center component small enough that a
    // single coarse tick exceeds its relative error budget.
    auto frame = angles_frame();
    constexpr double xyz[][3] = {{4, 4, 4}, {4.75, 4.5, 4.25}, {5.9, 4.3, 5.3}};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    DeviceInput input(frame);
    const std::vector<double> K = {0.051703999572000003, 0.0};
    cpu::Context ctx;
    cpu::AngleCosine reference(K);
    reference.build({ctx, frame});
    reference.launch({ctx, frame, 0, 0, true, true});
    reference.destroy({ctx, frame});
    const double expected = frame.span(kAtom_fx)[1];
    ASSERT_GT(std::abs(expected), 1e-5);
    ASSERT_LT(std::abs(expected), 2e-5);

    ATV::cuda::AngleCosine angle(K);
    angle.build({input.context, input.frame});
    angle.launch({input.context, input.frame, 0, 0});
    ATV::cuda::to_cpu(input.frame, frame);
    angle.destroy({input.context, input.frame});
    EXPECT_NEAR(frame.span(kAtom_fx)[1], expected, 1e-9 * std::abs(expected));
}
#endif

TEST(AngleCosine, LaunchWithoutEnergyOrStressRequestLeavesThemUntouched) {
    cpu::Frame host = angles_frame();
    DeviceInput input(host);
    ATV::cuda::AngleCosine angle({0.3, 1.7});
    ATV::cuda::BuildContext build{input.context, input.frame};
    angle.build(build);
    ATV::cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = false;
    ctx.stress_requested = false;
    angle.launch(ctx);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});
    EXPECT_EQ(host.meta.get(kEnergy), 0.0);
    for (int c = 0; c < 6; ++c)
        EXPECT_EQ(host.meta.get(kStress)[c], 0.0);
    EXPECT_GT(std::abs(host.span(kAtom_fy)[0]), 1e-3);
}

TEST(AngleCosine, LaunchReportsEnergyInAngleTermLikeCpu) {
    const std::vector<double> K = {1.4, 0.8};
    atv_test::potentials::expect_bonded_term(
        cpu::AngleCosine(K), ATV::cuda::AngleCosine(K), kEnergyAngle);
}

TEST(AngleCosine, BuildRejectsAngleTypeOutsideTable) {
    cpu::Frame host = angles_frame();
    DeviceInput input(host);
    ATV::cuda::AngleCosine angle({0.3}); // type 1 is used by two angles
    ATV::cuda::BuildContext build{input.context, input.frame};
    EXPECT_THROW(angle.build(build), std::invalid_argument);
    angle.destroy({input.context, input.frame});
}

TEST(AngleCosine, ConstructorRejectsEmptyTable) {
    EXPECT_THROW(ATV::cuda::AngleCosine(std::vector<double>{}),
                 std::invalid_argument);
}
