/// @file tests/cuda/semiempirical/internal/test_nddo_workspace.cu
/// @brief Single-step NDDO density, spin mixing and workspace checks.
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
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
    sei::NddoWorkspace work{ATV::semiempirical::SemiEmpiricalMethod::AM1};
    void prepare_trimer() {
        ATV::cpu::Frame atoms(3);
        for (int i = 0; i < 3; ++i) {
            atoms.span(ATV::kAtom_atomic_number)[i] = 1;
            atoms.span(ATV::kAtom_mass)[i] = 1;
            atoms.span(ATV::kAtom_x)[i] = i;
            atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0;
        }
        auto frame = ATV::cpu::to_cuda(atoms);
        work.unpaired = 1;
        work.ensure(frame, stream);
        ATV::cuda::destroy(frame);
    }
    void prepare_hydrogen() {
        ATV::cpu::Frame atom(1);
        atom.span(ATV::kAtom_atomic_number)[0] = 1;
        atom.span(ATV::kAtom_mass)[0] = 1;
        atom.span(ATV::kAtom_x)[0] = atom.span(ATV::kAtom_y)[0] =
            atom.span(ATV::kAtom_z)[0] = 0;
        auto frame = ATV::cpu::to_cuda(atom);
        work.unpaired = 1;
        work.ensure(frame, stream);
        ATV::cuda::destroy(frame);
        ASSERT_EQ(
            cudaMemsetAsync(work.metrics, 0, sizeof(sei::NddoMetrics), stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(work.p, 0, 3 * sizeof(double), stream),
                  cudaSuccess);
    }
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

#if defined(ATV_CUDA_PRECISION_DOUBLE)
TEST_F(NddoWorkspace, ReleaseClearsOutputViewsBeforeResizing) {
    prepare_hydrogen();
    work.release();
    EXPECT_EQ(work.host_output, nullptr);
    EXPECT_EQ(work.eigenvalues, nullptr);
    EXPECT_EQ(work.charges, nullptr);
    EXPECT_EQ(work.forces, nullptr);
    prepare_trimer();
    EXPECT_NE(work.host_output, nullptr);
    EXPECT_EQ(work.forces, work.charges + work.n_atoms);
}

TEST_F(NddoWorkspace, DiagonalizeRejectsNonfiniteBetaAndMasksBothPlanes) {
    prepare_hydrogen();
    const double focks[] = {-2, std::numeric_limits<double>::quiet_NaN()};
    ASSERT_EQ(cudaMemcpyAsync(work.f, focks, sizeof(focks),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    work.diagonalize(stream);
    double values[2];
    ASSERT_EQ(cudaMemcpyAsync(values, work.eigenvalues, sizeof(values),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics,
                              sizeof(sei::NddoMetrics), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_TRUE(work.host_metrics->failed);
    for (int spin = 0; spin < 2; ++spin) {
        EXPECT_EQ(work.host_metrics->spin_info[spin], 0);
        EXPECT_DOUBLE_EQ(values[spin], 1);
    }
}

#ifndef ATV_GPU_HIP
TEST_F(NddoWorkspace, DiagonalizeCapturesOccupiedProjectorsAcrossGapChanges) {
    prepare_trimer();
    cudaGraph_t graph;
    ASSERT_EQ(cudaGraphCreate(&graph, 0), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                            cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    work.diagonalize(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    // The narrow beta gap cannot be resolved within the SP2 budget.
    // Reverse the level order to rule out reuse of the first projector.
    for (double middle : {0., -1. - 1e-9, 1.}) {
        double f[] = {-1, 0, 0, 0, middle, 0, 0, 0, 1,
                      -1, 0, 0, 0, middle, 0, 0, 0, 1};
        if (middle == 1.) {
            // Rotate the lowest and highest levels by 45 degrees.
            for (int base : {0, 9}) {
                f[base] = f[base + 8] = 0;
                f[base + 2] = f[base + 6] = -1;
                f[base + 4] = 0;
            }
        }
        // Replaying a graph must clear both bounds and retry votes.
        sei::NddoMetrics previous{};
        previous.spectral_bound[0] = previous.spectral_bound[1] = 1e8;
        previous.spin_info[0] = previous.spin_info[1] = 1;
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &previous, sizeof(previous),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(f), cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        double result[18];
        ASSERT_EQ(cudaMemcpyAsync(result, work.next, sizeof(result),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics,
                                  sizeof(previous), cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (double bound : work.host_metrics->spectral_bound)
            EXPECT_DOUBLE_EQ(bound, std::max(1.0, std::abs(middle)));
        for (int i = 0; i < 18; ++i) {
            double expected =
                double(i == 0 || i == 4 || i == (middle < -1 ? 13 : 9));
            if (middle == 1.)
                expected =
                    i % 9 == 4 ? double(i == 4) : (i % 9 % 2 == 0 ? 0.5 : 0.);
            EXPECT_NEAR(result[i], expected, 1e-13);
        }
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}
#endif

TEST_F(NddoWorkspace, DensityClearsReusedEmptyBetaPlane) {
    prepare_hydrogen();
    const double orbitals[] = {1, 1};
    ASSERT_EQ(cudaMemcpyAsync(work.c, orbitals, sizeof(orbitals),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.next, orbitals, sizeof(orbitals),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    work.density(stream);
    double density[3];
    ASSERT_EQ(cudaMemcpyAsync(density, work.p, sizeof(density),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_DOUBLE_EQ(density[0], 1);
    EXPECT_DOUBLE_EQ(density[1], 1);
    EXPECT_DOUBLE_EQ(density[2], 0);
}

TEST_F(NddoWorkspace, DensityMasksInvalidOrbitalsAfterConvergence) {
    prepare_hydrogen();
    double bad[] = {std::numeric_limits<double>::quiet_NaN(), 1};
    for (int done : {0, 1}) {
        sei::NddoMetrics initial{};
        initial.converged = done;
        ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(work.c, bad, sizeof(bad),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        work.density(stream);
        ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics,
                                  sizeof(initial), cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(work.host_metrics->failed, 1 - done);
        EXPECT_EQ(work.host_metrics->converged, done);
    }
}

TEST_F(NddoWorkspace, DensityRejectsIncorrectProjectorTrace) {
    prepare_hydrogen();
    ASSERT_EQ(cudaMemsetAsync(work.c, 0, 2 * sizeof(double), stream),
              cudaSuccess);
    work.density(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics,
                              sizeof(sei::NddoMetrics), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->failed, 1);
}

TEST_F(NddoWorkspace, CheckRejectsStationaryEnergyWithUnresolvedSpinDensity) {
    prepare_hydrogen();
    sei::NddoMetrics initial{};
    initial.trial_delta = 1e-11;
    work.criterion.density_tol = 1e-10;
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream),
              cudaSuccess);
    work.check(stream);
    work.criterion.judge_spins(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->failed, 0);
    EXPECT_DOUBLE_EQ(work.host_metrics->energy_delta, 0);
    EXPECT_EQ(work.host_metrics->converged, 0);
}

TEST_F(NddoWorkspace, CheckPublishesResidualsBeforeCriterionVotes) {
    prepare_hydrogen();
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream),
              cudaSuccess);
    work.check(stream);
    sei::NddoMetrics measured{};
    ASSERT_EQ(cudaMemcpyAsync(&measured, work.metrics, sizeof(measured),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    work.criterion.judge_spins(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(measured),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(measured.iterations, 1);
    EXPECT_DOUBLE_EQ(measured.energy_delta, 0);
    EXPECT_DOUBLE_EQ(measured.density_delta, 0);
    EXPECT_EQ(measured.converged, 0);
    EXPECT_EQ(work.host_metrics->converged, 1);
}

TEST_F(NddoWorkspace, CheckSumsBothPhysicalSpinEnergiesBeforeMixing) {
    prepare_trimer();
    sei::NddoMetrics initial{};
    initial.nuclear_energy = 7;
    double p[27]{}, h[9]{}, f[18]{};
    p[9] = p[17] = p[22] = 1;
    h[0] = h[4] = h[8] = -2;
    f[0] = -3;
    f[8] = -5;
    f[13] = -6;
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(work.p, p, sizeof(p), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(work.h, h, sizeof(h), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(work.f, f, sizeof(f), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    work.check(stream);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    // Alpha contributes -6, beta -4, plus the single nuclear term.
    EXPECT_DOUBLE_EQ(work.host_metrics->energy, -3);
}

TEST_F(NddoWorkspace, CheckMixesBothSpinsWithCommonPulayWeights) {
    prepare_trimer();
    ASSERT_EQ(
        cudaMemsetAsync(work.metrics, 0, sizeof(sei::NddoMetrics), stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, 9 * sizeof(double), stream),
              cudaSuccess);
    double p[27]{};
    p[0] = 2;
    p[4] = p[9] = p[13] = p[18] = 1;
    ASSERT_EQ(
        cudaMemcpyAsync(work.p, p, sizeof(p), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    // Orthogonal errors in opposite spins with squared norms in ratio 1:4.
    // Minimize w0² + 4 w1² subject to w0 + w1 = 1.
    double first[18]{}, second[18]{};
    first[2] = first[6] = 1;
    second[11] = second[15] = 2;
    for (const auto* f : {first, second}) {
        ASSERT_EQ(cudaMemcpyAsync(work.f, f, sizeof(first),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        work.check(stream);
    }
    double mixed[18];
    ASSERT_EQ(cudaMemcpyAsync(mixed, work.f, sizeof(mixed),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int i = 0; i < 18; ++i)
        EXPECT_NEAR(mixed[i], 0.8 * first[i] + 0.2 * second[i], 1e-14);
}

TEST_F(NddoWorkspace, CheckRestartsSingularHistoryWithNewestFocks) {
    prepare_hydrogen();
    // Two distinct Focks with identical zero commutators. Keep the density
    // residual nonzero so both checks reach the Pulay step.
    sei::NddoMetrics initial{};
    initial.trial_delta = 1;
    ASSERT_EQ(cudaMemcpyAsync(work.metrics, &initial, sizeof(initial),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.h, 0, sizeof(double), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(work.f, 0, 2 * sizeof(double), stream),
              cudaSuccess);
    work.check(stream);
    const double newest[] = {2, 3};
    ASSERT_EQ(cudaMemcpyAsync(work.f, newest, sizeof(newest),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    work.check(stream);
    double f[2];
    ASSERT_EQ(
        cudaMemcpyAsync(f, work.f, sizeof(f), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(work.host_metrics, work.metrics, sizeof(initial),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(work.host_metrics->iterations, 2);
    EXPECT_EQ(work.host_metrics->failed, 0);
    EXPECT_DOUBLE_EQ(f[0], 2);
    EXPECT_DOUBLE_EQ(f[1], 3);
}
TEST_F(NddoWorkspace, StageKeepsClosedShellGraphInputStableAcrossCommit) {
    prepare_hydrogen();
    work.unpaired = 0;
    auto* const input = work.p;
    auto* const trial = work.pending_p;
    work.stage(stream);
    EXPECT_EQ(work.p, input);
    EXPECT_EQ(work.pending_p, trial);
    work.commit();
    EXPECT_EQ(work.accepted_p, trial);
    EXPECT_EQ(work.p, input);
    work.stage(stream);
    work.discard();
    EXPECT_EQ(work.accepted_p, trial);
    EXPECT_FALSE(work.pending);
}

#ifndef ATV_GPU_HIP
TEST_F(NddoWorkspace, DiagonalizeCapturesLargeClosedShellWithCallerStorage) {
    // A nondegenerate diagonal spectrum above the old batched solver limit.
    constexpr int n = 514;
    ATV::cpu::Frame atoms(n);
    for (int i = 0; i < n; ++i) {
        atoms.span(ATV::kAtom_atomic_number)[i] = 1;
        atoms.span(ATV::kAtom_mass)[i] = 1;
        atoms.span(ATV::kAtom_x)[i] = i;
        atoms.span(ATV::kAtom_y)[i] = atoms.span(ATV::kAtom_z)[i] = 0;
    }
    auto frame = ATV::cpu::to_cuda(atoms);
    work.ensure(frame, stream);
    ATV::cuda::destroy(frame);
    std::vector<double> matrix(n * n);
    for (int i = 0; i < n; ++i)
        matrix[i * (n + 1)] = n - i;
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(work.f, matrix.data(),
                                           matrix.size() * sizeof(double),
                                           cudaMemcpyHostToDevice, stream));
    ASSERT_EQ(cudaSuccess,
              cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    work.diagonalize(stream);
    cudaGraph_t graph;
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&exec, graph, 0));
    ASSERT_EQ(cudaSuccess, cudaGraphLaunch(exec, stream));
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(matrix.data(), work.eigenvalues,
                                           n * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(matrix[i], i + 1, 1e-10);
}
#endif
#else
TEST_F(NddoWorkspace, EnsureRejectsReducedPrecisionForOpenShell) {
    work.unpaired = 1;
    EXPECT_THROW(work.ensure(ATV::cuda::Frame{}, stream),
                 std::invalid_argument);
}
#endif
} // namespace
