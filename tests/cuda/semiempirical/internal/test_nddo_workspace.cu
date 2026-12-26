/// @file tests/cuda/semiempirical/internal/test_nddo_workspace.cu
/// @brief cuda/semiempirical/internal/nddo_workspace.cuh: the density_residual
///        reduction (single calls; no SCF loop) and the NddoWorkspace
///        constructor.
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace {
namespace sei = ATV::cuda::semiempirical::internal;

// The fixture carries the suite name (CamelCase of the file stem, also the
// struct sei::NddoWorkspace); every test of the file uses it.
class NddoWorkspace : public ::testing::Test {
  protected:
    cudaStream_t stream = nullptr;
    double* data = nullptr;
    void* scratch = nullptr;
    std::size_t bytes = 0;
    void SetUp() override {
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(&data, 19 * sizeof(double)), cudaSuccess);
        bytes = ATV::cuda::semiempirical::internal::
            density_residual_workspace_bytes(3);
        ASSERT_EQ(cudaMalloc(&scratch, bytes), cudaSuccess);
    }
    void TearDown() override {
        cudaStreamSynchronize(stream);
        cudaFree(scratch);
        cudaFree(data);
        cudaStreamDestroy(stream);
    }
    double reduce(const std::array<double, 9>& a,
                  const std::array<double, 9>& b) {
        EXPECT_EQ(cudaMemcpyAsync(data, a.data(), sizeof(a),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpyAsync(data + 9, b.data(), sizeof(b),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ATV::cuda::semiempirical::internal::density_residual(
            3, data, data + 9, data + 18, scratch, bytes, stream);
        double result = -1;
        EXPECT_EQ(cudaMemcpyAsync(&result, data + 18, sizeof(double),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return result;
    }
};
TEST_F(NddoWorkspace,
       DensityResidualReturnsMaximumComponentWithReusableScratch) {
    const std::array<double, 9> a{1, .2, -.3, .2, 2, .5, -.3, .5, 1};
    auto b = a;
    b[2] -= .125;
    b[6] -= .125;
    b[4] += .0625;
    EXPECT_DOUBLE_EQ(reduce(a, b), .125);
    EXPECT_DOUBLE_EQ(reduce(b, b), 0);
    EXPECT_DOUBLE_EQ(reduce(b, a), .125);
}
TEST_F(NddoWorkspace, DensityResidualReportsNonfiniteAsInfinite) {
    const std::array<double, 9> a{};
    auto b = a;
    b[4] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    b[4] = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isinf(reduce(a, b)));
    EXPECT_TRUE(std::isinf(reduce(b, b)));
    EXPECT_DOUBLE_EQ(reduce(a, a), 0);
}

TEST_F(NddoWorkspace, StagePreservesCapturedDensityAndIsolatesDiscard) {
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    work.n = 2;
    work.p = data;
    work.pending_p = data + 4;
    work.accepted_p = data + 8;
    const std::array<double, 4> density{1, .25, .25, 1};
    ASSERT_EQ(cudaMemcpyAsync(data, density.data(), sizeof(density),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    work.stage(stream);
    work.commit();
    ASSERT_EQ(work.p, data);
    ASSERT_EQ(cudaMemsetAsync(data, 0, sizeof(density), stream), cudaSuccess);
    work.stage(stream);
    work.discard();
    EXPECT_EQ(work.p, data);
    std::array<double, 4> accepted{};
    ASSERT_EQ(cudaMemcpyAsync(accepted.data(), work.accepted_p,
                              sizeof(accepted), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(accepted, density);
}

#ifndef ATV_GPU_HIP
TEST_F(NddoWorkspace, DiagonalizeCapturesLargeFockMatrix) {
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    constexpr int n = 768;
    work.n = n;
    ASSERT_EQ(cudaMalloc(&work.matrices, 2 * n * n * sizeof(double)),
              cudaSuccess);
    work.f = work.matrices;
    work.c = work.f + n * n;
    ASSERT_EQ(cudaMalloc(&work.eigenvalues, n * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
    sei::check_solver(cusolverDnCreate(&work.solver));
    sei::check_solver(cusolverDnSetStream(work.solver, stream));
    sei::check_blas(cublasCreate(&work.blas));
    sei::check_blas(cublasSetStream(work.blas, stream));
    work.setup_solver();
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_NO_THROW(work.diagonalize(stream));
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(NddoMetrics, DecideAcceptsBothThresholdsAtTheBudget) {
    sei::NddoMetrics m;
    m.energy_delta = HUGE_VAL;
    m.decide(2, 1e-10, 1e-12);
    ASSERT_TRUE(m.valid);
    EXPECT_EQ(m.verdict, ATV::Verdict::Continue);
    m.energy_delta = 1e-12;
    m.density_delta = 1e-10;
    m.decide(2, 1e-10, 1e-12);
    EXPECT_EQ(m.verdict, ATV::Verdict::Converged);
    EXPECT_EQ(m.iterations, 2);
}

TEST(NddoMetrics, DecideRejectsInvalidIteratesBeforeConvergence) {
    sei::NddoMetrics good;
    good.iterations = 1;
    for (int fault = 0; fault < 6; ++fault) {
        auto m = good;
        switch (fault) {
        case 0:
            m.pair_error = 1;
            break;
        case 1:
            m.eigen_info = -1;
            break;
        case 2:
            m.energy = NAN;
            break;
        case 3:
            m.density_delta = HUGE_VAL;
            break;
        case 4:
            m.energy_delta = HUGE_VAL;
            break;
        case 5:
            m.iterations = 0;
            m.energy_delta = NAN;
            break;
        }
        m.decide(3, 1e-10, 1e-12);
        EXPECT_FALSE(m.valid);
        EXPECT_EQ(m.verdict, ATV::Verdict::Stop);
    }
}

TEST(NddoMetrics, DecideExhaustsWithEitherResidualAboveTolerance) {
    for (bool density : {false, true}) {
        sei::NddoMetrics m;
        m.iterations = 1;
        (density ? m.density_delta : m.energy_delta) = 1;
        m.decide(2, 1e-10, 1e-12);
        EXPECT_TRUE(m.valid);
        EXPECT_EQ(m.verdict, ATV::Verdict::Stop);
    }
}

TEST(NddoStep, LaunchPublishesOnlyTheRequestedCheckFromTheGraph) {
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    ATV::Plan<ATV::cuda::Component> plan;
    const int check = ATV::slot_of(ATV::nddo::Phase::check);
    plan.slots.resize(work.stages.size());
    plan.slots[check].ops.push_back({&work.stages[check]});
    work.setup_observers(plan, 2);
    EXPECT_EQ(work.checks, nullptr);
    plan.slots[check].ops.push_back({&work.criterion});
    work.setup_observers(plan, 2);
    ASSERT_NE(work.checks, nullptr);
    work.checks[0] = {};
    work.checks[1] = {};
    work.checks[1].energy = -4.5;
    work.checks[1].energy_delta = .125;
    work.checks[1].density_delta = .25;
    ATV::cuda::Context ctx{};
    ATV::cuda::Frame frame{};
    ATV::ConvergenceMetrics metrics{};
    ctx.loop.metrics = &metrics;
    work.stages[check].launch({ctx, frame, check, 1});
    EXPECT_DOUBLE_EQ(metrics.energy, -4.5);
    EXPECT_DOUBLE_EQ(metrics.energy_change, .125);
    EXPECT_DOUBLE_EQ(metrics.residual, .25);
}
#endif

TEST_F(NddoWorkspace, ConstructorRecordsExplicitMethod) {
    using ATV::semiempirical::SemiEmpiricalMethod;
    for (const auto method :
         {SemiEmpiricalMethod::AM1, SemiEmpiricalMethod::RM1,
          SemiEmpiricalMethod::MNDO, SemiEmpiricalMethod::PM3}) {
        sei::NddoWorkspace workspace(method);
        EXPECT_EQ(workspace.method, method);
        EXPECT_EQ(workspace.result.method, method);
        EXPECT_EQ(workspace.matrices, nullptr);
        EXPECT_FALSE(workspace.accepted);
        EXPECT_FALSE(workspace.pending);
    }
}

TEST_F(NddoWorkspace, ConstructorRejectsInvalidMethod) {
    using ATV::semiempirical::SemiEmpiricalMethod;
    EXPECT_THROW(sei::NddoWorkspace(static_cast<SemiEmpiricalMethod>(-1)),
                 std::invalid_argument);
}
} // namespace
