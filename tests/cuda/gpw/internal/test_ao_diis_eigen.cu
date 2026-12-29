/// @file tests/cuda/gpw/internal/test_ao_diis_eigen.cu
/// @brief Unit tests of `cuda::gpw::internal::AoDiisEigenDevice`
///        (cuda/gpw/internal/ao_diis_eigen.cuh): DIIS residual, eigen /
///        density, force-state finalisation, DIIS steps and the coupled UKS
///        Pulay step against host oracles (no full SCF).
/// Host oracles: `linalg::diis_error`, `diagonalize_fock`, `build_density_matrix`.

#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/linalg/pulay.h"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/gpw/internal/ao_diis_eigen.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using ATV::cpu::linalg::build_density_matrix;
using ATV::cpu::linalg::CanonicalOrth;
using ATV::cpu::linalg::diagonalize_fock;
using ATV::cpu::linalg::RealMatrix;
using ATV::cuda::gpw::internal::AoDiisEigenDevice;

namespace ATV::cuda::gpw::internal
{
struct PairedDiisProbe
{
    /// Place a host H into the work matrix, column-major n×n.
    static const double* upload_H(AoDiisEigenDevice& channel, const double* H)
    {
        check(cudaMemcpyAsync(channel.d_H_, H, channel.n_ * channel.n_ * sizeof(double), cudaMemcpyHostToDevice,
                              channel.stream_));
        return channel.d_H_;
    }
    /// Largest |e| of the commutator residual of a host H.
    static double residual(AoDiisEigenDevice& channel, const double* H)
    {
        const double* d_peak = channel.residual_device(upload_H(channel, H));
        double peak = 0;
        check(cudaMemcpyAsync(&peak, d_peak, sizeof(peak), cudaMemcpyDeviceToHost, channel.stream_));
        check(cudaStreamSynchronize(channel.stream_));
        return peak;
    }
    static double step(AoDiisEigenDevice& channel, const double* H)
    {
        const double peak = residual(channel, H);
        channel.advance();
        return peak;
    }
    /// Commutator residual of the last `residual`, m×m.
    static std::vector<double> error(const AoDiisEigenDevice& channel)
    {
        std::vector<double> e(channel.m_ * channel.m_);
        check(cudaMemcpyAsync(e.data(), channel.d_err_, e.size() * sizeof(double), cudaMemcpyDeviceToHost,
                              channel.stream_));
        check(cudaStreamSynchronize(channel.stream_));
        return e;
    }
    static const double* gram(const AoDiisEigenDevice& channel) { return channel.d_c_; }

    static std::array<int, 2> cursor(const AoDiisEigenDevice& channel)
    {
        return {channel.hist_count_, channel.hist_start_};
    }
    static RealMatrix P(const AoDiisEigenDevice& channel)
    {
        RealMatrix result = xt::zeros<double>({channel.n_, channel.n_});
        channel.download_P(result.data());
        return result;
    }

    static RealMatrix H(const AoDiisEigenDevice& channel)
    {
        RealMatrix result = xt::zeros<double>({channel.n_, channel.n_});
        check(cudaMemcpyAsync(result.data(), channel.d_H_, result.size() * sizeof(double), cudaMemcpyDeviceToHost,
                              channel.stream_));
        check(cudaStreamSynchronize(channel.stream_));
        return result;
    }

  private:
    static void check(cudaError_t error)
    {
        if (error != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(error));
    }
};
} // namespace ATV::cuda::gpw::internal

using Probe = ATV::cuda::gpw::internal::PairedDiisProbe;

namespace
{

/// Small well-conditioned SPD S and symmetric H for n=3.
void make_toy(RealMatrix& S, RealMatrix& H, RealMatrix& P, int& n_occ)
{
    const int n = 3;
    n_occ = 1;
    S = xt::zeros<double>({n, n});
    H = xt::zeros<double>({n, n});
    // S = I + small off-diag (SPD)
    S(0, 0) = 1.0;
    S(1, 1) = 1.0;
    S(2, 2) = 1.0;
    S(0, 1) = S(1, 0) = 0.15;
    S(0, 2) = S(2, 0) = 0.05;
    S(1, 2) = S(2, 1) = 0.10;
    // Symmetric H
    H(0, 0) = -0.9;
    H(1, 1) = -0.4;
    H(2, 2) = 0.2;
    H(0, 1) = H(1, 0) = -0.12;
    H(0, 2) = H(2, 0) = 0.03;
    H(1, 2) = H(2, 1) = -0.07;
    CanonicalOrth orth(S, 1e-10);
    auto [eig, C] = diagonalize_fock(H, orth.X);
    (void)eig;
    P = build_density_matrix(C, n_occ, n, 2.0);
}

double max_abs_diff(const double* a, const double* b, int n)
{
    double m = 0.0;
    for (int i = 0; i < n; ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

} // namespace

#ifndef ATV_GPU_HIP

namespace
{
__global__ void enable_residual(cudaGraphConditionalHandle handle) { cudaGraphSetConditional(handle, 1); }
} // namespace

TEST(AoDiisEigenDevice, ResidualDeviceCapturesDenseGemmInConditionalNode)
{
    constexpr int n = 864;
    std::vector<double> identity(n * n);
    for (int i = 0; i < n; ++i)
        identity[i * (n + 1)] = 1;
    cudaStream_t stream = nullptr;
    cudaStream_t side = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&side), cudaSuccess);
    AoDiisEigenDevice dev;
    dev.build(side, n, n, 0, n / 2, 2.0, 0.0);
    dev.upload_SX(identity.data(), identity.data());
    dev.upload_P(identity.data());
    ASSERT_EQ(cudaStreamSynchronize(side), cudaSuccess);
    const double* residual = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ATV::cuda::graph_capture::splice_conditional(
        stream, side, cudaGraphCondTypeIf,
        [&](cudaGraphConditionalHandle handle) { enable_residual<<<1, 1, 0, stream>>>(handle); },
        [&](cudaStream_t, cudaGraphConditionalHandle) { residual = dev.residual_device(dev.d_P()); });
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    double value = -1;
    ASSERT_EQ(cudaMemcpy(&value, residual, sizeof(value), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(value, 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    dev.destroy();
    cudaStreamDestroy(side);
    cudaStreamDestroy(stream);
}
#endif

TEST(AoDiisEigenDevice, ResidualDeviceMatchesHostDiisError)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P;
    int n_occ = 0;
    make_toy(S, H, P, n_occ);
    const int n = 3;
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));
    ASSERT_EQ(m, n);

    const RealMatrix e_host = ATV::cpu::linalg::diis_error(H, P, S, orth.X);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    AoDiisEigenDevice dev;
    dev.build(stream, n, m, /*max_vectors=*/4, n_occ, /*occ_factor=*/2.0,
              /*level_shift=*/0.0);
    dev.upload_SX(S.data(), orth.X.data());
    dev.upload_P(P.data());

    Probe::residual(dev, H.data());
    const std::vector<double> e_dev = Probe::error(dev);

    const double d = max_abs_diff(e_host.data(), e_dev.data(), m * m);
    EXPECT_LE(d, 1e-10) << "max|e_dev-e_host|=" << d;

    cudaStreamDestroy(stream);
}

/// Device-resident H → eigen payload (cuda-gpw-device-payload). No H2D of H.
TEST(AoDiisEigenDevice, EigenFromDeviceMatchesHostDiagonalizeAndDensity)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P0;
    int n_occ = 0;
    make_toy(S, H, P0, n_occ);
    const int n = 3;
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));

    auto [eig_h, C_h] = diagonalize_fock(H, orth.X);
    RealMatrix P_h = build_density_matrix(C_h, n_occ, n, 2.0);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    AoDiisEigenDevice dev;
    dev.build(stream, n, m, /*max_vectors=*/0, n_occ, 2.0, 0.0);
    dev.upload_SX(S.data(), orth.X.data());
    dev.upload_P(P0.data());

    // Upload H once to a device buffer (setup boundary), then eigen_from_device.
    double* d_H = nullptr;
    ASSERT_EQ(cudaMalloc(&d_H, static_cast<size_t>(n * n) * sizeof(double)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(d_H, H.data(), static_cast<size_t>(n * n) * sizeof(double), cudaMemcpyHostToDevice, stream),
        cudaSuccess);

    std::vector<double> eig_d(static_cast<size_t>(m));
    std::vector<double> C_d(static_cast<size_t>(n * m));
    dev.eigen_from_device(d_H, eig_d.data(), C_d.data());

    double de = 0.0;
    for (int i = 0; i < m; ++i)
        de = std::max(de, std::abs(eig_d[static_cast<size_t>(i)] - eig_h(i)));
    EXPECT_LE(de, 1e-9) << "max|eig_from_device-host|=" << de;

    RealMatrix P_d = xt::zeros<double>({n, n});
    dev.download_P(P_d.data());
    const double dP = max_abs_diff(P_h.data(), P_d.data(), n * n);
    EXPECT_LE(dP, 1e-10) << "max|P_from_device-host|=" << dP;

    // Repeated retrieval matches eigen_from_device buffers.
    std::vector<double> eig2(static_cast<size_t>(m));
    std::vector<double> C2(static_cast<size_t>(n * m));
    dev.download_eigenpair(eig2.data(), C2.data());
    EXPECT_LE(max_abs_diff(eig_d.data(), eig2.data(), m), 0.0);
    EXPECT_LE(max_abs_diff(C_d.data(), C2.data(), n * m), 0.0);

    cudaFree(d_H);
    cudaStreamDestroy(stream);
}

TEST(AoDiisEigenDevice, FinalizePhysicalForceStateBuildsWeightAndKeepsAcceptedDensity)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix accepted;
    int occupied = 0;
    make_toy(S, H, accepted, occupied);
    CanonicalOrth orth(S, 1e-10);
    const auto [seed_eig, seed_C] = diagonalize_fock(H, orth.X);
    H(0, 0) += .37;
    H(0, 2) = H(2, 0) = -.21;
    const auto [physical_eig, physical_C] = diagonalize_fock(H, orth.X);
    const auto canonical = build_density_matrix(physical_C, occupied, 3, 2.0);
    ASSERT_GT(max_abs_diff(canonical.data(), accepted.data(), 9), .1)
        << "accepted P must differ from the raw-H canonical density";
    RealMatrix expected_W = xt::zeros<double>({3, 3});
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            for (int o = 0; o < occupied; ++o)
                expected_W(i, j) += 2 * physical_eig(o) * physical_C(i, o) * physical_C(j, o);
        }
    }

    struct DeviceBoundary
    {
        cudaStream_t stream = nullptr;
        double* H = nullptr;
        DeviceBoundary() = default;
        DeviceBoundary(const DeviceBoundary&) = delete;
        DeviceBoundary& operator=(const DeviceBoundary&) = delete;
        ~DeviceBoundary()
        {
            cudaFree(H);
            cudaStreamDestroy(stream);
        }
    } boundary;
    ASSERT_EQ(cudaStreamCreate(&boundary.stream), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&boundary.H, 9 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(boundary.H, H.data(), 9 * sizeof(double), cudaMemcpyHostToDevice, boundary.stream),
              cudaSuccess);
    AoDiisEigenDevice device;
    device.build(boundary.stream, 3, 3, 4, occupied, 2, .7);
    device.upload_SX(S.data(), orth.X.data());
    device.upload_P(accepted.data());
    device.upload_C(seed_C.data());
    // Seed both DIIS and the shifted eigenspace. The force state must instead
    // use the supplied raw physical H, with no shift or history extrapolation.
    Probe::step(device, H.data());
    device.upload_P(accepted.data());
    device.reserve_force_state();
    for (int repeat = 0; repeat < 2; ++repeat)
    {
#ifndef ATV_GPU_HIP
        // A host wait or pageable status copy invalidates stream capture.
        ASSERT_EQ(cudaStreamBeginCapture(boundary.stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
#endif
        device.finalize_physical_force_state(boundary.H);
#ifndef ATV_GPU_HIP
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(boundary.stream, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, boundary.stream), cudaSuccess);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
#endif
        std::array<double, 9> got_P{};
        std::array<double, 9> got_W{};
        std::array<double, 9> physical{};
        std::array<double, 3> got_eig{};
        device.download_P(got_P.data());
        device.download_eigenpair(got_eig.data(), nullptr);
        ASSERT_EQ(cudaMemcpyAsync(physical.data(), device.d_physical_P(), sizeof(physical), cudaMemcpyDeviceToHost,
                                  boundary.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(got_W.data(), device.d_W(), sizeof(got_W), cudaMemcpyDeviceToHost, boundary.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(boundary.stream), cudaSuccess);
        EXPECT_EQ(max_abs_diff(got_P.data(), accepted.data(), 9), 0);
        EXPECT_LE(max_abs_diff(physical.data(), canonical.data(), 9), 1e-10);
        EXPECT_LE(max_abs_diff(got_W.data(), expected_W.data(), 9), 1e-10);
        EXPECT_LE(max_abs_diff(got_eig.data(), physical_eig.data(), 3), 1e-10);
    }
}

TEST(AoDiisEigenDevice, FinalizePhysicalForceStateGivesZeroWeightForEmptyChannel)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix unused;
    int ignored = 0;
    make_toy(S, H, unused, ignored);
    CanonicalOrth orth(S, 1e-10);
    RealMatrix zero = xt::zeros<double>({3, 3});
    struct DeviceBoundary
    {
        cudaStream_t stream = nullptr;
        double* H = nullptr;
        DeviceBoundary() = default;
        DeviceBoundary(const DeviceBoundary&) = delete;
        DeviceBoundary& operator=(const DeviceBoundary&) = delete;
        ~DeviceBoundary()
        {
            cudaFree(H);
            cudaStreamDestroy(stream);
        }
    } boundary;
    ASSERT_EQ(cudaStreamCreate(&boundary.stream), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&boundary.H, 9 * sizeof(double)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(boundary.H, H.data(), 9 * sizeof(double), cudaMemcpyHostToDevice, boundary.stream),
              cudaSuccess);
    AoDiisEigenDevice device;
    device.build(boundary.stream, 3, 3, 0, 0, 1, .7);
    device.upload_SX(S.data(), orth.X.data());
    device.upload_P(zero.data());
    EXPECT_THROW(device.finalize_physical_force_state(boundary.H), std::logic_error);
    device.reserve_force_state();
    device.finalize_physical_force_state(boundary.H);
    device.download_eigenpair(nullptr, nullptr);
    std::array<double, 9> got_W{};
    std::array<double, 9> got_P{};
    std::array<double, 9> physical{};
    device.download_P(got_P.data());
    ASSERT_EQ(cudaMemcpyAsync(physical.data(), device.d_physical_P(), sizeof(physical), cudaMemcpyDeviceToHost,
                              boundary.stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(got_W.data(), device.d_W(), sizeof(got_W), cudaMemcpyDeviceToHost, boundary.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(boundary.stream), cudaSuccess);
    for (int i = 0; i < 9; ++i)
    {
        EXPECT_EQ(got_P[i], 0);
        EXPECT_EQ(physical[i], 0);
        EXPECT_EQ(got_W[i], 0);
    }
}

TEST(AoDiisEigenDevice, StepKeepsElectronCountOverTwoDiisSteps)
{
    // Two steps with DIIS depth 4: second advance must not throw and P stays
    // symmetric positive-ish (trace ≈ 2 * n_occ for RKS factor 2).
    RealMatrix S;
    RealMatrix H;
    RealMatrix P;
    int n_occ = 0;
    make_toy(S, H, P, n_occ);
    const int n = 3;
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    AoDiisEigenDevice dev;
    dev.build(stream, n, m, /*max_vectors=*/4, n_occ, 2.0, 0.0);
    dev.upload_SX(S.data(), orth.X.data());
    dev.upload_P(P.data());
    dev.reset();

    const double e0 = Probe::step(dev, H.data());
    EXPECT_GE(e0, 0.0);

    // Perturb H slightly for a second residual.
    RealMatrix H2 = H;
    H2(0, 0) += 0.01;
    const double e1 = Probe::step(dev, H2.data());
    EXPECT_GE(e1, 0.0);

    RealMatrix P_out = xt::zeros<double>({n, n});
    dev.download_P(P_out.data());
    // Closed-shell: Tr(P S) = 2 * n_occ (not Tr(P) when S ≠ I).
    double trPS = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            trPS += P_out(i, j) * S(j, i);
    }
    EXPECT_NEAR(trPS, 2.0 * n_occ, 1e-8);

    cudaStreamDestroy(stream);
}

// ── UKS single-channel (occ_factor=1; cuda-gpw-uks-device-diis) ────────────

TEST(AoDiisEigenDevice, ResidualDeviceMatchesHostDiisErrorForUksChannel)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P_rks;
    int n_occ_rks = 0;
    make_toy(S, H, P_rks, n_occ_rks);
    (void)P_rks;
    const int n = 3;
    const int n_alpha = 2; // open-shell-ish channel on toy
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));
    auto [eig_h, C_h] = diagonalize_fock(H, orth.X);
    (void)eig_h;
    RealMatrix P_a = build_density_matrix(C_h, n_alpha, n, 1.0);

    const RealMatrix e_host = ATV::cpu::linalg::diis_error(H, P_a, S, orth.X);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    AoDiisEigenDevice dev;
    dev.build(stream, n, m, /*max_vectors=*/4, n_alpha, /*occ_factor=*/1.0,
              /*level_shift=*/0.0);
    dev.upload_SX(S.data(), orth.X.data());
    dev.upload_P(P_a.data());

    Probe::residual(dev, H.data());
    const std::vector<double> e_dev = Probe::error(dev);
    const double de = max_abs_diff(e_host.data(), e_dev.data(), m * m);
    EXPECT_LE(de, 1e-10) << "max|e_dev-e_host| UKS=" << de;

    cudaStreamDestroy(stream);
}

TEST(AoDiisEigenDevice, EigenFromDeviceMatchesHostDensityForUksChannel)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P_rks;
    int n_occ_rks = 0;
    make_toy(S, H, P_rks, n_occ_rks);
    (void)P_rks;
    const int n = 3;
    const int n_alpha = 2; // open-shell-ish channel on toy
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));
    auto [eig_h, C_h] = diagonalize_fock(H, orth.X);
    (void)eig_h;
    RealMatrix P_a = build_density_matrix(C_h, n_alpha, n, 1.0);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    // Eigen + density with occ_factor=1.
    RealMatrix P_host = build_density_matrix(C_h, n_alpha, n, 1.0);
    std::vector<double> eig_d(static_cast<size_t>(m));
    std::vector<double> C_d(static_cast<size_t>(n * m));
    // Eigen-only path (no DIIS).
    AoDiisEigenDevice eigen_dev;
    eigen_dev.build(stream, n, m, /*max_vectors=*/0, n_alpha, 1.0, 0.0);
    eigen_dev.upload_SX(S.data(), orth.X.data());
    eigen_dev.upload_P(P_a.data());
    eigen_dev.eigen_from_device(Probe::upload_H(eigen_dev, H.data()), eig_d.data(), C_d.data());
    RealMatrix P_d = xt::zeros<double>({n, n});
    eigen_dev.download_P(P_d.data());
    const double dP = max_abs_diff(P_host.data(), P_d.data(), n * n);
    EXPECT_LE(dP, 1e-10) << "max|P_dev-P_host| UKS factor-1=" << dP;

    double trPS = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            trPS += P_d(i, j) * S(j, i);
    }
    EXPECT_NEAR(trPS, 1.0 * n_alpha, 1e-8);

    cudaStreamDestroy(stream);
}

TEST(AoDiisEigenDevice, StepGivesZeroDensityAndResidualForEmptyChannel)
{
    // High-spin channel with n_occ=0 must yield P=0 and zero residual.
    RealMatrix S;
    RealMatrix H;
    RealMatrix P_rks;
    int n_occ_rks = 0;
    make_toy(S, H, P_rks, n_occ_rks);
    const int n = 3;
    CanonicalOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));
    RealMatrix P0 = xt::zeros<double>({n, n});

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    AoDiisEigenDevice beta;
    beta.build(stream, n, m, /*max_vectors=*/4, /*n_occ=*/0, 1.0, 0.0);
    beta.upload_SX(S.data(), orth.X.data());
    beta.upload_P(P0.data());
    beta.reset();

    const double err = Probe::step(beta, H.data());
    EXPECT_NEAR(err, 0.0, 1e-12);

    RealMatrix P_out = xt::zeros<double>({n, n});
    beta.download_P(P_out.data());
    for (int i = 0; i < n * n; ++i)
        EXPECT_NEAR(P_out.data()[i], 0.0, 1e-14);

    cudaStreamDestroy(stream);
}

TEST(AoDiisEigenDevice, AdvanceKeepsLatestOperatorForUnresolvedPointScatterPivot)
{
    RealMatrix identity = xt::eye<double>(2);
    RealMatrix p = {{2., 0.}, {0., 0.}};
    RealMatrix h = {{-1., 0.}, {0., 1.}};
    AoDiisEigenDevice device;
    device.build(nullptr, 2, 2, 3, 1, 2., 0.);
    device.upload_SX(identity.data(), identity.data());
    device.reset();
    // Three collinear commutators give a singular bordered system.
    // Decimal couplings leave a nonzero pivot after FP64 elimination.
    for (double v : {0.1, 0.2, 0.3})
    {
        h(0, 1) = h(1, 0) = v;
        device.upload_P(p.data());
        Probe::residual(device, h.data());
        device.advance(nullptr, /*point_scatter=*/true);
    }
    const auto latest = Probe::H(device);
    EXPECT_EQ(latest(0, 1), h(0, 1));
    EXPECT_EQ(latest(1, 0), h(1, 0));
}

TEST(AoDiisEigenDevice, AdvanceRegularizesDependentResidualsByTheirOwnNorm)
{
    RealMatrix identity = xt::eye<double>(2);
    RealMatrix p = {{2., 0.}, {0., 0.}};
    RealMatrix h = {{-1., 0.}, {0., 1.}};
    AoDiisEigenDevice device;
    device.build(nullptr, 2, 2, 3, 1, 2., 0.);
    device.upload_SX(identity.data(), identity.data());
    device.reset();
    for (double v : {0.125, 0.25})
    {
        h(0, 1) = h(1, 0) = v;
        device.upload_P(p.data());
        Probe::residual(device, h.data());
        device.advance(nullptr, false, 0.25);
    }
    // B proportional to [[1,2],[2,4]] gives weights (4/3,-1/3).
    EXPECT_NEAR(Probe::H(device)(0, 1), 1. / 12., 1e-14);
}

TEST(AoDiisEigenDevice, StepMixesResolvedResidualsAtSmallScale)
{
    RealMatrix identity = xt::eye<double>(2);
    RealMatrix p = {{2., 0.}, {0., 0.}};
    RealMatrix h = {{-1., 0.}, {0., 1.}};
    AoDiisEigenDevice device;
    device.build(nullptr, 2, 2, 2, 1, 2., 0.);
    device.upload_SX(identity.data(), identity.data());
    device.reset();
    // Equal and opposite residuals have a unique half-and-half mix.
    for (double v : {-0x1p-30, 0x1p-30})
    {
        h(0, 1) = h(1, 0) = v;
        device.upload_P(p.data());
        Probe::step(device, h.data());
    }
    const auto mixed = Probe::H(device);
    EXPECT_EQ(mixed(0, 1), 0.);
    EXPECT_EQ(mixed(1, 0), 0.);
}

TEST(AoDiisEigenDevice, StepCountsBothRestrictedSpinResiduals)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P;
    int occupied = 0;
    make_toy(S, H, P, occupied);
    H(0, 0) += 0.1; // P commutes with the unperturbed generalized problem.
    auto check = [&] {
        CanonicalOrth orth(S, 1e-10);
        const auto residual = ATV::cpu::linalg::diis_error(H, P, S, orth.X);
        double expected = 0.;
        double peak = 0.;
        for (double value : residual)
        {
            expected += 2. * value * value;
            peak = std::max(peak, std::abs(value));
        }
        ASSERT_GT(expected, 0.);
        AoDiisEigenDevice device;
        device.build(nullptr, static_cast<int>(S.shape(0)), static_cast<int>(orth.X.shape(1)), 4, occupied, 2., 0.);
        device.upload_SX(S.data(), orth.X.data());
        device.upload_P(P.data());
        device.reset();
        EXPECT_NEAR(Probe::step(device, H.data()), peak, 1e-12 * peak);
        double gram = 0.;
        ASSERT_EQ(cudaMemcpy(&gram, Probe::gram(device), sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_NEAR(gram, expected, 1e-12 * expected);
    };
    check();
    // Put the largest commutator entry in the final partial block, with
    // nonzero contributions to the Gram diagonal in earlier blocks too.
    constexpr int n = 33;
    S = xt::eye<double>(n);
    H = xt::zeros<double>({n, n});
    P = xt::zeros<double>({n, n});
    P(n - 1, n - 1) = 2.;
    for (int j = 0; j < n - 1; ++j)
        H(j, n - 1) = H(n - 1, j) = j + 1.;
    check();
}

TEST(AoDiisEigenDevice, BuildKeepsBuffersAndForgetsStateForEqualShape)
{
    RealMatrix S;
    RealMatrix H;
    RealMatrix P;
    int occupied = 0;
    make_toy(S, H, P, occupied);
    CanonicalOrth orth(S, 1e-10);
    const auto solve = [&](AoDiisEigenDevice& device) {
        device.build(nullptr, 3, 3, 4, occupied, 2., .7);
        device.upload_SX(S.data(), orth.X.data());
        device.upload_P(P.data());
        Probe::step(device, H.data());
        return Probe::P(device);
    };
    AoDiisEigenDevice reused;
    AoDiisEigenDevice fresh;
    solve(reused);
    H(0, 1) = H(1, 0) = .3; // the next geometry
    const auto* density = reused.d_P();
    const auto* orbitals = reused.d_C();
    const auto expected = solve(fresh);
    const auto actual = solve(reused);
    EXPECT_EQ(reused.d_P(), density);
    EXPECT_EQ(reused.d_C(), orbitals);
    EXPECT_EQ(Probe::cursor(reused), Probe::cursor(fresh));
    EXPECT_LE(max_abs_diff(actual.data(), expected.data(), 9), 1e-13);
    // Another depth needs other buffers.
    reused.build(nullptr, 3, 3, 0, occupied, 2., 0.);
    reused.upload_SX(S.data(), orth.X.data());
    reused.upload_P(P.data());
    Probe::step(reused, H.data());
    const auto [levels, C] = diagonalize_fock(H, orth.X);
    const auto plain = build_density_matrix(C, occupied, 3, 2.);
    EXPECT_LE(max_abs_diff(Probe::P(reused).data(), plain.data(), 9), 1e-10);
}

namespace
{
void paired_require(bool ok, const char* label)
{
    if (!ok)
        throw std::runtime_error(label);
}
double paired_difference(const RealMatrix& a, const RealMatrix& b)
{
    double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        result = std::max(result, std::abs(a.data()[i] - b.data()[i]));
    return result;
}
RealMatrix paired_field(int n, int step, bool beta, bool near)
{
    RealMatrix h = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            double value = i == j ? -.8 + .33 * i : .03 * std::sin((i + 1) * (j + 2));
            const double scale = near ? 1e-3 * step : 1.;
            value += scale * (.04 * std::sin((i + 1) * (j + 1) + .7 * step + (beta ? .4 : 0)) +
                              .025 * std::cos(.31 * step * (i + j + 1) + (beta ? .7 : 0)));
            h(i, j) = h(j, i) = value;
        }
    }
    return h;
}
struct CoupledStream
{
    cudaStream_t stream = nullptr;
    CoupledStream() { paired_require(cudaStreamCreate(&stream) == cudaSuccess, "paired stream create"); }
    CoupledStream(const CoupledStream&) = delete;
    CoupledStream& operator=(const CoupledStream&) = delete;
    ~CoupledStream()
    {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
};
void check_coupled_oracle(const char* name, bool empty, bool near, bool singular)
{
    constexpr int n = 4;
    RealMatrix S = xt::eye<double>(n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < i; ++j)
            S(i, j) = S(j, i) = .03 / (1 + i - j);
    }
    ATV::cpu::linalg::CanonicalOrth orth(S, 1e-12);
    const auto initial = paired_field(n, 1, false, false);
    auto [epsilon, C] = ATV::cpu::linalg::diagonalize_fock(initial, orth.X);
    const auto Pa = ATV::cpu::linalg::build_density_matrix(C, 2, n, 1.);
    const auto Pb = ATV::cpu::linalg::build_density_matrix(C, empty ? 0 : 1, n, 1.);
    CoupledStream execution;
    auto* const stream = execution.stream;
    {
        const int depth = near ? 2 : 3;
        AoDiisEigenDevice a;
        AoDiisEigenDevice b;
        a.build(stream, n, n, depth, 2, 1., 0);
        b.build(stream, n, n, depth, empty ? 0 : 1, 1., 0);
        a.upload_SX(S.data(), orth.X.data());
        b.upload_SX(S.data(), orth.X.data());
        ATV::cpu::linalg::internal::DIISMixer cpu(depth);
        ATV::cpu::linalg::internal::DIISMixer independent_a(depth);
        ATV::cpu::linalg::internal::DIISMixer independent_b(depth);
        double maxH = 0;
        double maxP = 0;
        double counterfactual = 0;
        for (int round = 0; round < 2; ++round)
        {
            a.reset();
            b.reset();
            cpu.reset();
            independent_a.reset();
            independent_b.reset();
            const int steps = near ? 5 : 9;
            for (int step = 0; step < steps; ++step)
            {
                const auto Ha = paired_field(n, singular ? 2 : step + 2, false, near);
                const auto Hb = paired_field(n, singular ? 2 : step + 2, true, near);
                a.upload_P(Pa.data());
                b.upload_P(Pb.data());
                Probe::residual(a, Ha.data());
                Probe::residual(b, Hb.data());
                const auto ea = ATV::cpu::linalg::diis_error(Ha, Pa, S, orth.X);
                const auto eb = ATV::cpu::linalg::diis_error(Hb, Pb, S, orth.X);
                const auto [mixeda, mixedb] = cpu.step(Ha, ea, Hb, eb);
                const auto own_a = independent_a.step(Ha, ea);
                const auto own_b = independent_b.step(Hb, eb);
                counterfactual =
                    std::max({counterfactual, paired_difference(mixeda, own_a), paired_difference(mixedb, own_b)});
                a.advance_paired(b);
                const auto actuala = Probe::H(a);
                const auto actualb = Probe::H(b);
                maxH = std::max({maxH, paired_difference(actuala, mixeda), paired_difference(actualb, mixedb)});
                const auto [epsa, Ca] = ATV::cpu::linalg::diagonalize_fock(mixeda, orth.X);
                const auto [epsb, Cb] = ATV::cpu::linalg::diagonalize_fock(mixedb, orth.X);
                const auto expecteda = ATV::cpu::linalg::build_density_matrix(Ca, 2, n, 1.);
                const auto expectedb = ATV::cpu::linalg::build_density_matrix(Cb, empty ? 0 : 1, n, 1.);
                RealMatrix actualPa = xt::zeros<double>({n, n});
                RealMatrix actualPb = actualPa;
                a.download_P(actualPa.data());
                b.download_P(actualPb.data());
                maxP = std::max({maxP, paired_difference(actualPa, expecteda), paired_difference(actualPb, expectedb)});
                if (empty)
                {
                    paired_require(std::ranges::all_of(actualPb, [](double x) { return x == 0; }),
                                   "empty beta density");
                }
            }
        }
        std::printf("PAIRED_COMPONENT %s max_H=%.17g max_P=%.17g "
                    "independent_coeff_counterfactual=%.17g empty=%d depth=%d "
                    "reset_rounds=2\n",
                    name, maxH, maxP, counterfactual, static_cast<int>(empty), depth);
        paired_require(maxH < 1e-8 && maxP < 1e-8, "coupled CPU mixer/eigen oracle gate");
        if (!singular && !empty)
            paired_require(counterfactual > 1e-6, "oracle must distinguish independent spin coefficients");
    }
}

} // namespace
TEST(AoDiisEigenDevice, AdvancePairedMatchesCpuWithHistoryWrapAndReset)
{
    check_coupled_oracle("wrapped", false, false, false);
}
TEST(AoDiisEigenDevice, AdvancePairedMatchesCpuForEmptyBetaWithHistoryWrapAndReset)
{
    check_coupled_oracle("empty-beta-wrapped", true, false, false);
}
TEST(AoDiisEigenDevice, AdvancePairedMatchesCpuForNearRankDeficientHistory)
{
    check_coupled_oracle("near-rankdef", false, true, false);
}
TEST(AoDiisEigenDevice, AdvancePairedKeepsBothLatestOperatorsForSingularHistory)
{
    check_coupled_oracle("singular", false, false, true);
}

TEST(AoDiisEigenDevice, AdvancePairedRejectsMismatchedBindingsBeforeMutation)
{
    // n, orthonormal m, borrowed stream, history depth, count, cursor, self.
    for (int mismatch = 0; mismatch < 7; ++mismatch)
    {
        SCOPED_TRACE(mismatch);
        CoupledStream execution;
        CoupledStream another;
        AoDiisEigenDevice a;
        AoDiisEigenDevice b;
        auto initialize = [](AoDiisEigenDevice& channel, int n, int m, int depth, cudaStream_t stream) {
            channel.build(stream, n, m, depth, 1, 1., 0.);
            RealMatrix S = xt::eye<double>(n);
            RealMatrix X = xt::zeros<double>({n, m});
            RealMatrix P = xt::zeros<double>({n, n});
            for (int i = 0; i < m; ++i)
                X(i, i) = 1;
            P(0, 0) = 1;
            const auto H = paired_field(n, 2, false, false);
            channel.upload_SX(S.data(), X.data());
            channel.upload_P(P.data());
            Probe::residual(channel,
                            H.data()); // Also fences all initialization uploads.
        };
        initialize(a, 4, 4, 3, execution.stream);
        initialize(b, mismatch == 0 ? 3 : 4, mismatch == 0 || mismatch == 1 ? 3 : 4, mismatch == 3 ? 2 : 3,
                   mismatch == 2 ? another.stream : execution.stream);
        if (mismatch == 4)
            a.advance();
        if (mismatch == 5)
        {
            // Both have full count three, with distinct circular start slots.
            for (int i = 0; i < 4; ++i)
                a.advance();
            for (int i = 0; i < 3; ++i)
                b.advance();
        }
        const auto before_a = Probe::cursor(a);
        const auto before_b = Probe::cursor(b);
        const auto Ha = Probe::H(a);
        const auto Hb = Probe::H(b);
        const auto Pa = Probe::P(a);
        const auto Pb = Probe::P(b);
        EXPECT_THROW(a.advance_paired(mismatch == 6 ? a : b), std::invalid_argument);
        EXPECT_EQ(Probe::cursor(a), before_a);
        EXPECT_EQ(Probe::cursor(b), before_b);
        EXPECT_DOUBLE_EQ(paired_difference(Probe::H(a), Ha), 0);
        EXPECT_DOUBLE_EQ(paired_difference(Probe::H(b), Hb), 0);
        EXPECT_DOUBLE_EQ(paired_difference(Probe::P(a), Pa), 0);
        EXPECT_DOUBLE_EQ(paired_difference(Probe::P(b), Pb), 0);
    }
}
