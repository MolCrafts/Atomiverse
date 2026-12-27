/// @file tests/cuda/dynamics/test_velocity_verlet.cu
/// @brief Unit tests of `cuda::md::VelocityVerlet` (cuda/dynamics/velocity_verlet.cuh):
///        the drift wraps with image bookkeeping (LAMMPS Domain::pbc, r +
///        H·image follows the step) in orthorhombic and triclinic cells and
///        keeps the sub-ulp position correction; a faulted force column is
///        not integrated and the fault is stamped with row, tag and step;
///        and one MD step against the CPU class in every units style.
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;

namespace {

// The wrapped result combines two three-component translations in the
// 10 Å cell.
constexpr double kTol = atv_test::tolerance<ATV::cuda::pos_t>(1e-12, 6 * 10);

double unwrapped(const cpu::Frame& f, int i, int a) {
    double u = a == 0   ? f.span(kAtom_x)[i]
               : a == 1 ? f.span(kAtom_y)[i]
                        : f.span(kAtom_z)[i];
    for (int b = 0; b < 3; ++b)
        u +=
            f.box.cell()(a, b) * static_cast<double>(f.span(kAtom_image)(i, b));
    return u;
}

// One velocity-Verlet drift with zero force: r ← r + v dt, then the wrap.
void drift_once(cpu::Frame& host) {
    ATV::cuda::Frame frame = cpu::to_cuda(host);
    ATV::cuda::Context context;
    ATV::cuda::geom_t cell[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell[3 * i + j] = host.box.cell()(i, j);
    context.host_box.assign_cell(cell);
    ATV::cuda::md::VelocityVerlet vv(1.0);
    vv.launch({context, frame, slot_of(md::Phase::initial_integrate), 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    ATV::cuda::to_cpu(frame, host);
    ATV::cuda::destroy(frame);
}

cpu::Frame movers(const cpu::Box& box) {
    cpu::Frame f(2);
    // Row 0 leaves through +x, row 1 through -y and +z.
    f.span(kAtom_x)[0] = 9.95;
    f.span(kAtom_y)[0] = 4.0;
    f.span(kAtom_z)[0] = 3.0;
    f.span(kAtom_vx)[0] = 0.1;
    f.span(kAtom_x)[1] = 5.0;
    f.span(kAtom_y)[1] = 0.02;
    f.span(kAtom_z)[1] = 7.95;
    f.span(kAtom_vy)[1] = -0.1;
    f.span(kAtom_vz)[1] = 0.1;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = box;
    return f;
}

/// @brief Host frame of `n` atoms in an orthorhombic box of edge `L`.
cpu::Frame precision_frame(int n, double L) {
    cpu::Frame f(n);
    f.set_nlocal(n);
    f.box.set_cell(Mat3::diagonal(L, L, L));
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = 1.0 + i;
        f.span(kAtom_y)[i] = 2.0 + i;
        f.span(kAtom_z)[i] = 3.0 + i;
        f.span(kAtom_mass)[i] = 12.0;
        f.span(kAtom_tag)[i] = 41 + i;
        f.span(kAtom_type)[i] = 0;
    }
    f.rebuild_tag_index(0, n);
    return f;
}

/// @brief Device fault record of `frame` (synchronous copy).
cuda::ForceFault read_fault(const cuda::Frame& frame) {
    cuda::ForceFault fault{};
    EXPECT_EQ(cudaMemcpy(&fault, frame.force_fault, sizeof(fault),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return fault;
}

__global__ void store_k(cuda::fixed_t* f, cuda::ForceFault* fault, int row,
                        double value) {
    cuda::store_force(f, row, value, fault);
}

} // namespace

TEST(VelocityVerlet, GraphEpochTracksBorrowedTimestepExactly) {
    ATV::cuda::md::VelocityVerlet verlet(.001);
    const auto epoch = verlet.graph_epoch();
    verlet = ATV::cuda::md::VelocityVerlet(std::nextafter(.001, .002));
    EXPECT_NE(verlet.graph_epoch(), epoch);
    verlet = ATV::cuda::md::VelocityVerlet(.001);
    EXPECT_EQ(verlet.graph_epoch(), epoch);
}

TEST(VelocityVerlet, LaunchWrapsAndCountsImagesInOrthorhombicCell) {
    cpu::Frame host = movers(cpu::Box::orthorhombic(10.0, 9.0, 8.0));
    double expected[2][3];
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            expected[i][a] = unwrapped(host, i, a)
                             + (a == 0   ? host.span(kAtom_vx)[i]
                                : a == 1 ? host.span(kAtom_vy)[i]
                                         : host.span(kAtom_vz)[i]);
    drift_once(host);
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 1);
    EXPECT_EQ(host.span(kAtom_image)(1, 1), -1);
    EXPECT_EQ(host.span(kAtom_image)(1, 2), 1);
    EXPECT_NEAR(host.span(kAtom_x)[0], 0.05, kTol);
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(unwrapped(host, i, a), expected[i][a], kTol)
                << "row " << i << " axis " << a;
}

TEST(VelocityVerlet, LaunchWrapsAndCountsImagesInTriclinicCell) {
    Mat3 cell = Mat3::diagonal(10.0, 9.0, 8.0);
    cell(0, 1) = 2.0;  // xy
    cell(1, 2) = -1.0; // yz
    cpu::Frame host = movers(cpu::Box(cell));
    double expected[2][3];
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            expected[i][a] = unwrapped(host, i, a)
                             + (a == 0   ? host.span(kAtom_vx)[i]
                                : a == 1 ? host.span(kAtom_vy)[i]
                                         : host.span(kAtom_vz)[i]);
    drift_once(host);
    int moved = 0;
    for (int i = 0; i < 2; ++i)
        for (int b = 0; b < 3; ++b)
            moved += std::abs(int(host.span(kAtom_image)(i, b)));
    EXPECT_GT(moved, 0);
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(unwrapped(host, i, a), expected[i][a], kTol)
                << "row " << i << " axis " << a;
}

TEST(VelocityVerlet, LaunchWrapCountsImageAtIntegrationPrecision) {
    constexpr double L = 40.0, dt = 1.0, v = 5.0e-7;
    cpu::Frame host = precision_frame(1, L);
    host.span(kAtom_x)[0] = L - 2.0e-7;
    host.span(kAtom_vx)[0] = v;
    cuda::Frame d = cpu::to_cuda(host);
    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cuda::Context ctx{};
    ctx.stream = stream;
    cuda::geom_t cell[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
    ctx.host_box.assign_cell(cell);
    cuda::md::VelocityVerlet vv(dt);
    vv.launch({ctx, d, slot_of(md::Phase::initial_integrate), 0});
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cuda::to_cpu(d, host);
    // FP64 integration retains the offset. In FP32 the input rounds to L;
    // the drift is below half an ulp there and wraps exactly to zero.
    const cuda::mixed_t after = cuda::mixed_t(L - 2.0e-7) + cuda::mixed_t(v);
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 1);
    EXPECT_NEAR(host.span(kAtom_x)[0], after - L, 1.0e-12);
    EXPECT_EQ(host.span(kAtom_vx)[0],
              cuda::mixed_t(v)); // zero force: velocity untouched
    cudaStreamDestroy(stream);
    cuda::destroy(d);
}

TEST(VelocityVerlet, LaunchSkipsFaultedForcesAndStampsTagAndStep) {
    constexpr double L = 30.0;
    cpu::Frame host = precision_frame(2, L);
    host.span(kAtom_vx)[0] = 1.0e-3;
    cuda::Frame d = cpu::to_cuda(host);
    store_k<<<1, 1>>>(d.atoms.fx, d.force_fault, 1, std::nan(""));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(read_fault(d).kinds, cuda::ForceFault::kConversion);

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cuda::Context ctx{};
    ctx.stream = stream;
    cuda::geom_t cell[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
    ctx.host_box.assign_cell(cell);
    cuda::md::VelocityVerlet vv(1.0);
    vv.launch({ctx, d, slot_of(md::Phase::initial_integrate), 7});
    vv.launch({ctx, d, slot_of(md::Phase::final_integrate), 7});
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<cuda::pos_t> x(2);
    std::vector<cuda::mixed_t> vx(2);
    ASSERT_EQ(cudaMemcpy(x.data(), d.atoms.x, 2 * sizeof(cuda::pos_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(vx.data(), d.atoms.vx, 2 * sizeof(cuda::mixed_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(double(x[0]), double(cuda::pos_t(1.0))); // nothing moved
    EXPECT_EQ(double(vx[0]), double(cuda::mixed_t(1.0e-3)));

    const cuda::ForceFault fault = read_fault(d);
    EXPECT_EQ(fault.row, 1);
    EXPECT_EQ(fault.step, 7);
    EXPECT_EQ(fault.tag, 42);
    try {
        cuda::to_cpu(d, host);
        ADD_FAILURE() << "to_cpu accepted a faulted force";
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("atom tag 42"), std::string::npos) << what;
        EXPECT_NE(what.find("step 7"), std::string::npos) << what;
    }
    cudaStreamDestroy(stream);
    cuda::destroy(d);
}

TEST(VelocityVerlet, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("VelocityVerletLJ");
}
