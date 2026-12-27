/// @file tests/cuda/semiempirical/internal/test_nddo_workspace.cu
/// @brief cuda/semiempirical/internal/nddo_workspace.cuh: the density_residual
///        reduction (single calls; no SCF loop) and the NddoWorkspace
///        constructor.
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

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
    work.result.converged = work.forces_valid = true;
    work.result.forces_ev_a = {1., 2., 3.};
    work.discard();
    EXPECT_FALSE(work.result.converged);
    EXPECT_FALSE(work.forces_valid);
    EXPECT_TRUE(work.result.forces_ev_a.empty());
    EXPECT_TRUE(work.accepted);
    EXPECT_EQ(work.p, data);
    std::array<double, 4> accepted{};
    ASSERT_EQ(cudaMemcpyAsync(accepted.data(), work.accepted_p,
                              sizeof(accepted), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(accepted, density);
}

TEST_F(NddoWorkspace, PublishRejectsForceErrorsBeforeWritingFrame) {
    sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
    work.n = work.n_atoms = 1;
    work.p = data;
    ASSERT_EQ(cudaMemsetAsync(data, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.atoms, sizeof(sei::NDDOAtom)), cudaSuccess);
    const sei::NDDOAtom atom{0, 1, 1.};
    ASSERT_EQ(cudaMemcpyAsync(work.atoms, &atom, sizeof(atom),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.charges, sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.forces, 3 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&work.metrics, sizeof(sei::NddoMetrics)), cudaSuccess);
    ASSERT_EQ(cudaMallocHost(&work.host_metrics, sizeof(sei::NddoMetrics)),
              cudaSuccess);
    // No charge, energy or force storage is accessible on the error path.
    ATV::cuda::Frame frame{};
    using ATV::cuda::ForceFault;
    ASSERT_EQ(cudaMalloc(&frame.force_fault, sizeof(ForceFault)), cudaSuccess);
    for (bool rotation : {false, true}) {
        sei::NddoMetrics m{};
        m.verdict = ATV::Verdict::Converged;
        m.rotation_error = rotation;
        m.pair_error = !rotation;
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &m, sizeof(m),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        work.forces_valid = true;
        EXPECT_THROW(work.publish(frame, stream, false), std::runtime_error);
        EXPECT_FALSE(work.forces_valid);
#ifndef ATV_GPU_HIP
        // A nested publication must be capturable, even on failure.
        ForceFault fault{};
        ASSERT_EQ(cudaMemcpyAsync(frame.force_fault, &fault, sizeof(fault),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        work.forces_valid = true;
        ASSERT_EQ(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
        EXPECT_NO_THROW(work.publish(frame, stream, true));
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&fault, frame.force_fault, sizeof(fault),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(fault.kinds, ForceFault::kNddoForce);
        EXPECT_THROW(ATV::cuda::throw_if_force_fault(frame),
                     std::runtime_error);
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
#endif
    }
    EXPECT_EQ(cudaFree(frame.force_fault), cudaSuccess);
}

#ifndef ATV_GPU_HIP
TEST_F(NddoWorkspace, DiagonalizeCapturesLargeFockMatrix) {
    for (const int n : {513, 768}) {
        SCOPED_TRACE(n);
        sei::NddoWorkspace work(ATV::semiempirical::SemiEmpiricalMethod::AM1);
        work.n = n;
        work.occupied = n / 2;
        ASSERT_EQ(cudaMalloc(&work.matrices, 2 * n * n * sizeof(double)),
                  cudaSuccess);
        work.f = work.matrices;
        work.c = work.f + n * n;
        ASSERT_EQ(cudaMalloc(&work.eigenvalues, n * sizeof(double)),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(&work.metrics, sizeof(sei::NddoMetrics)),
                  cudaSuccess);
        sei::check_solver(cusolverDnCreate(&work.solver));
        sei::check_solver(cusolverDnSetStream(work.solver, stream));
        sei::check_blas(cublasCreate(&work.blas));
        sei::check_blas(cublasSetStream(work.blas, stream));
        work.setup_solver();
        ASSERT_EQ(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
        EXPECT_NO_THROW(work.diagonalize(stream));
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

        // Dirichlet second difference couples every adjacent pair of blocks.
        // Eigenvalues are 2 - 2 cos(j pi/(n+1)), spectral norm below four.
        std::vector<double> a(n * n), vectors(n * n), values(n);
        const auto bytes = a.size() * sizeof(double);
        sei::NddoMetrics status{};
        // Reverse the coupling on replay. The spectrum is unchanged but
        // the orbitals must follow the new matrix.
        for (double coupling : {-1., 1., 0.}) {
            std::fill(a.begin(), a.end(), 0.);
            for (int i = 0; i < n; ++i) {
                a[i * n + i] = 2.;
                if (i + 1 < n)
                    a[i * n + i + 1] = coupling;
            }
            ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes,
                                      cudaMemcpyHostToDevice, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);

            ASSERT_EQ(cudaMemcpyAsync(&status, work.metrics, sizeof(status),
                                      cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(values.data(), work.eigenvalues,
                                      n * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(vectors.data(), work.c, bytes,
                                      cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            const double one = 1., zero = 0.;
            sei::check_blas(cublasDgemm(work.blas, CUBLAS_OP_T, CUBLAS_OP_N, n,
                                        n, n, &one, work.c, n, work.c, n, &zero,
                                        work.f, n));
            ASSERT_EQ(cudaMemcpyAsync(a.data(), work.f, bytes,
                                      cudaMemcpyDeviceToHost, stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(status.eigen_info, 0);
            ASSERT_TRUE(std::is_sorted(values.begin(), values.end()));
            double orthogonal = 0., residual = 0.;
            for (int j = 0; j < n; ++j) {
                ASSERT_NEAR(
                    values[j],
                    2.
                        - 2. * std::abs(coupling)
                              * std::cos((j + 1) * std::acos(-1.) / (n + 1)),
                    1.e-11);
                double norm = 0.;
                for (int i = 0; i < n; ++i) {
                    const int k = j * n + i;
                    const double r =
                        (2. - values[j]) * vectors[k]
                        + coupling * (i ? vectors[k - 1] : 0.)
                        + coupling * (i + 1 < n ? vectors[k + 1] : 0.);
                    norm += r * r;
                    ASSERT_TRUE(std::isfinite(a[k]));
                    orthogonal =
                        std::max(orthogonal, std::abs(a[k] - (i == j)));
                }
                ASSERT_TRUE(std::isfinite(norm));
                residual = std::max(residual, std::sqrt(norm) / 4.);
            }
            EXPECT_LT(orthogonal, 1.e-12);
            EXPECT_LT(residual, 1.e-11);
        }

        // A weak occupied-virtual coupling has a known projector even
        // though rotations within either degenerate space are arbitrary.
        std::fill(a.begin(), a.end(), 0.);
        std::fill(vectors.begin(), vectors.end(), 0.);
        for (int i = 0; i < n; ++i) {
            vectors[i * n + i] = 1.;
            a[i * n + i] = i < work.occupied ? -1. : 1.;
        }
        constexpr double coupling = 8.e-5;
        a[n - 1] = coupling;
        ASSERT_EQ(cudaMemcpyAsync(work.c, vectors.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(vectors.data(), work.c, bytes,
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        double projector = 0.;
        for (int j = 0; j < work.occupied; ++j)
            projector += vectors[j * n] * vectors[j * n + n - 1];
        EXPECT_NEAR(projector, -.5 * coupling / std::hypot(1., coupling),
                    1.e-15);

        a[0] = std::numeric_limits<double>::quiet_NaN();
        ASSERT_EQ(cudaMemcpyAsync(work.f, a.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&status, work.metrics, sizeof(status),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_NE(status.eigen_info, 0);
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    }
}

TEST(NddoMetrics, MeasureAcceptsBothThresholdsAtTheBudget) {
    sei::NddoMetrics m;
    m.energy_delta = HUGE_VAL;
    m.cap = 2;
    m.dtol = 1e-10;
    m.etol = 1e-12;
    sei::begin_vote(m);
    ASSERT_TRUE(m.valid);
    EXPECT_EQ(m.verdict, ATV::Verdict::Continue);
    m.energy_delta = 1e-12;
    m.density_delta = 1e-10;
    m.cap = 2;
    m.dtol = 1e-10;
    m.etol = 1e-12;
    sei::begin_vote(m);
    EXPECT_EQ(m.verdict, ATV::Verdict::Converged);
    EXPECT_EQ(m.iterations, 2);
}

TEST(NddoMetrics, MeasureRejectsInvalidIteratesBeforeConvergence) {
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
        m.cap = 3;
        m.dtol = 1e-10;
        m.etol = 1e-12;
        sei::begin_vote(m);
        EXPECT_FALSE(m.valid);
        EXPECT_EQ(m.verdict, ATV::Verdict::Stop);
    }
}

TEST(NddoMetrics, MeasureExhaustsWithEitherResidualAboveTolerance) {
    for (bool density : {false, true}) {
        sei::NddoMetrics m;
        m.iterations = 1;
        (density ? m.density_delta : m.energy_delta) = 1;
        m.cap = 2;
        m.dtol = 1e-10;
        m.etol = 1e-12;
        sei::begin_vote(m);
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
