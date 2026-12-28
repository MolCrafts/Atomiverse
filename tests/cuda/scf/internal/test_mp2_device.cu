/// @file tests/cuda/scf/internal/test_mp2_device.cu
/// @brief `cuda::scf::internal::MP2Device`: single-transform MP2 primitive
///        checks; no SCF or convergence loop.
#ifdef ATV_HAS_HF

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>
#include <xtensor/containers/xadapt.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/mp2_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"

namespace {

struct Input {
    ATV::cuda::scf::SCFWorkspace ws;
    ATV::cuda::Frame frame;
    cudaStream_t stream = nullptr;
    std::vector<double> coefficients, eri, energies;

    Input(int n, int occupied)
        : coefficients(n * n), eri(n * n * n * n), energies(n) {
        ws.n = n;
        ws.n_occ = occupied;
        for (int p = 0; p < n; ++p) {
            energies[p] = p < occupied ? -1.0 + p * 0.2 : 0.4 + p * 0.3;
            for (int mu = 0; mu < n; ++mu)
                coefficients[mu + p * n] =
                    0.2 * std::sin(1.0 + mu + 2.0 * p) + (mu == p ? 0.8 : 0.0);
        }
        for (int s = 0; s < n; ++s)
            for (int l = 0; l < n; ++l)
                for (int v = 0; v < n; ++v)
                    for (int m = 0; m < n; ++m)
                        eri[m + n * (v + n * (l + n * s))] =
                            0.005
                            * (1 + m + 2 * v + 3 * l + 5 * s + 0.1 * m * s);
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        ATV_CUDA_CHECK(cudaMalloc(&ws.C, coefficients.size() * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&ws.ERI, eri.size() * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&ws.eig, energies.size() * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&frame.scalars, sizeof(ATV::SystemScalars)));
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.C, coefficients.data(),
                                       coefficients.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.ERI, eri.data(),
                                       eri.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        upload_energies();
        set_energy(2.0);
    }

    ~Input() {
        cudaStreamSynchronize(stream);
        cudaFree(ws.C);
        cudaFree(ws.ERI);
        cudaFree(ws.eig);
        cudaFree(frame.scalars);
        cudaStreamDestroy(stream);
    }

    void upload_energies() {
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.eig, energies.data(),
                                       energies.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
    }

    void set_energy(double energy_ev) {
        ATV::SystemScalars scalars{};
        scalars.energy = energy_ev;
        ATV_CUDA_CHECK(cudaMemcpyAsync(frame.scalars, &scalars, sizeof(scalars),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    double energy_ev() const {
        ATV::SystemScalars scalars{};
        ATV_CUDA_CHECK(cudaMemcpyAsync(&scalars, frame.scalars, sizeof(scalars),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        return scalars.energy;
    }

    double integral(int i, int a, int j, int b) const {
        double value = 0.0;
        const int n = ws.n;
        for (int s = 0; s < n; ++s)
            for (int l = 0; l < n; ++l)
                for (int v = 0; v < n; ++v)
                    for (int m = 0; m < n; ++m)
                        value +=
                            eri[m + n * (v + n * (l + n * s))]
                            * coefficients[m + n * i] * coefficients[v + n * a]
                            * coefficients[l + n * j] * coefficients[s + n * b];
        return value;
    }
};

TEST(MP2Device, EvaluateMatchesDirectFourIndexSum) {
    Input input(5, 3);
    constexpr int frozen = 1;
    constexpr double os_scale = 1.2, ss_scale = 1.0 / 3.0;
    ATV::cuda::scf::internal::MP2Device mp2;
    mp2.build(input.ws, frozen, os_scale, ss_scale, 1u << 20, input.frame,
              input.stream);
    mp2.begin(input.frame, true, input.stream);
    constexpr double hf = -3.0;
    input.set_energy(hf * ATV::units::kHartreeInEv);
    mp2.evaluate(input.ws, input.frame, input.stream);
    double reference = 0.0;
    const auto got = mp2.result(input.stream, reference);
    double os = 0.0, ss = 0.0;
    for (int i = frozen; i < input.ws.n_occ; ++i)
        for (int j = frozen; j < input.ws.n_occ; ++j)
            for (int a = input.ws.n_occ; a < input.ws.n; ++a)
                for (int b = input.ws.n_occ; b < input.ws.n; ++b) {
                    const double direct = input.integral(i, a, j, b);
                    const double exchange = input.integral(i, b, j, a);
                    const double denom = input.energies[i] + input.energies[j]
                                         - input.energies[a]
                                         - input.energies[b];
                    os += direct * direct / denom;
                    ss += direct * (direct - exchange) / denom;
                }
    EXPECT_NEAR(got.e_corr_os, os, 1e-11);
    EXPECT_NEAR(got.e_corr_ss, ss, 1e-11);
    EXPECT_NEAR(got.e_corr, os_scale * os + ss_scale * ss, 1e-11);
    EXPECT_NEAR(got.e_tot, hf + got.e_corr, 1e-11);
    EXPECT_NEAR(reference, hf, 1e-14);
    EXPECT_EQ(got.frozen, frozen);
    EXPECT_FALSE(got.ri);
    EXPECT_NEAR(input.energy_ev(), 2.0 + got.e_tot * ATV::units::kHartreeInEv,
                1e-11);
}

TEST(MP2Device, EvaluateMatchesCpuUnrestrictedRectangularSpinBlocks) {
    using namespace ATV::cpu::scf;
    // The two transform buffers need about 500 KiB per occupied
    // column. Fit two, forcing a one-column alpha tail.
    constexpr int n = 32;
    Input a(n, 3), b(n, 2);
    internal::IntegralWorkspace ints;
    ints.ERI.resize({n, n, n, n});
    RealMatrix ca = RealMatrix::from_shape({n, n}), cb = ca;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            ca(i, j) = a.coefficients[i + n * j];
            cb(i, j) = b.coefficients[i + n * j] =
                a.coefficients[n - 1 - i + n * j];
            for (int k = 0; k < n; ++k)
                for (int l = 0; l < n; ++l)
                    ints.ERI(i, j, k, l) = a.eri[i + n * (j + n * (k + n * l))];
        }
    ATV_CUDA_CHECK(cudaMemcpyAsync(b.ws.C, b.coefficients.data(),
                                   n * n * sizeof(double),
                                   cudaMemcpyHostToDevice, a.stream));
    // With no beta electrons only the alpha exchange block survives.
    // Rebuild on the same workspace to catch stale opposite-spin terms.
    ATV::cuda::scf::internal::MP2Device mp2;
    for (int occupied : {2, 0}) {
        SCOPED_TRACE(occupied);
        RealVector fa = xt::zeros<double>({n}), fb = fa;
        fa(0) = fa(1) = fa(2) = 1;
        for (int j = 0; j < occupied; ++j)
            fb(j) = 1;
        SlaterDeterminant det(ca, xt::adapt(a.energies), fa, 3, cb,
                              xt::adapt(b.energies), fb, occupied);
        const auto cpu = ump2_energy(ints.view(), det, -10, 1.2, 0.5);
        ATV::cuda::scf::internal::UhfBeta beta;
        beta.C = b.ws.C;
        beta.eig = b.ws.eig;
        beta.n_occ = occupied;
        mp2.build(a.ws, 0, 1.2, 0.5, 1300u << 10, a.frame, a.stream, &beta);
        mp2.begin(a.frame, false, a.stream);
        a.set_energy(-10 * ATV::units::kHartreeInEv);
        mp2.evaluate(a.ws, a.frame, a.stream);
        double reference = 0;
        const auto gpu = mp2.result(a.stream, reference);
        EXPECT_NEAR(reference, -10, 1e-14);
        EXPECT_NEAR(a.energy_ev() / ATV::units::kHartreeInEv, cpu.e_tot,
                    1e-9 * std::abs(cpu.e_tot));
        EXPECT_NEAR(gpu.e_corr_os, cpu.e_corr_os,
                    1e-9 * std::abs(cpu.e_corr_os));
        EXPECT_NEAR(gpu.e_corr_ss, cpu.e_corr_ss,
                    1e-9 * std::abs(cpu.e_corr_ss));
        EXPECT_NEAR(gpu.e_corr, cpu.e_corr, 1e-9 * std::abs(cpu.e_corr));
        EXPECT_NEAR(gpu.e_tot, cpu.e_tot, 1e-9 * std::abs(cpu.e_tot));
    }
}

TEST(MP2Device, EvaluateReturnsZeroForEmptyCorrelationSpace) {
    for (int occupied : {2, 3}) {
        Input input(3, occupied);
        ATV::cuda::scf::internal::MP2Device mp2;
        const int frozen = occupied == 2 ? occupied : 0;
        mp2.build(input.ws, frozen, 1.0, 1.0, 1u << 20, input.frame,
                  input.stream);
        mp2.begin(input.frame, false, input.stream);
        input.set_energy(-2.0 * ATV::units::kHartreeInEv);
        mp2.evaluate(input.ws, input.frame, input.stream);
        double reference = 0;
        const auto got = mp2.result(input.stream, reference);
        EXPECT_EQ(got.e_corr, 0.0);
        EXPECT_EQ(got.e_corr_os, 0.0);
        EXPECT_EQ(got.e_corr_ss, 0.0);
        EXPECT_NEAR(got.e_tot, -2.0, 1e-14);
    }
}

TEST(MP2Device, ResultRejectsInvalidDenominator) {
    Input input(4, 2);
    for (double& energy : input.energies)
        energy = 0.0;
    input.upload_energies();
    ATV::cuda::scf::internal::MP2Device mp2;
    mp2.build(input.ws, 0, 1.0, 1.0, 1u << 20, input.frame, input.stream);
    mp2.begin(input.frame, false, input.stream);
    mp2.evaluate(input.ws, input.frame, input.stream);
    double reference = 0.0;
    EXPECT_THROW(mp2.result(input.stream, reference), std::invalid_argument);
}

TEST(MP2Device, BuildRejectsInvalidFrozenCount) {
    Input input(4, 2);
    ATV::cuda::scf::internal::MP2Device mp2;
    EXPECT_THROW(
        mp2.build(input.ws, 3, 1.0, 1.0, 1u << 20, input.frame, input.stream),
        std::invalid_argument);
}

TEST(MP2Device, BuildRejectsFrozenUnrestrictedOrbitals) {
    Input input(4, 2);
    ATV::cuda::scf::internal::UhfBeta beta;
    beta.C = input.ws.C;
    beta.eig = input.ws.eig;
    beta.n_occ = 1;
    ATV::cuda::scf::internal::MP2Device mp2;
    EXPECT_THROW(mp2.build(input.ws, 1, 1.0, 1.0, 1u << 20, input.frame,
                           input.stream, &beta),
                 std::invalid_argument);
}

TEST(MP2Device, BuildRejectsNonfiniteSpinScales) {
    Input input(4, 2);
    ATV::cuda::scf::internal::MP2Device mp2;
    EXPECT_THROW(mp2.build(input.ws, 0, std::numeric_limits<double>::infinity(),
                           1.0, 1u << 20, input.frame, input.stream),
                 std::invalid_argument);
    EXPECT_THROW(mp2.build(input.ws, 0, 1.0,
                           std::numeric_limits<double>::quiet_NaN(), 1u << 20,
                           input.frame, input.stream),
                 std::invalid_argument);
}

TEST(MP2Device, BuildRejectsInsufficientBudget) {
    Input input(4, 2);
    ATV::cuda::scf::internal::MP2Device mp2;
    EXPECT_THROW(mp2.build(input.ws, 0, 1.0, 1.0, 1, input.frame, input.stream),
                 std::length_error);
}

} // namespace
#endif // ATV_HAS_HF
