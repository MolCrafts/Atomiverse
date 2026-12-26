#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/metallic.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
using ATV::cuda::gpw::internal::Filling;
using ATV::cuda::gpw::internal::Metallic;
using ATV::electronic::Smearing;

TEST(Metallic, ConstructorRejectsInvalidFillingInputs) {
    constexpr auto fd = Smearing::fermi_dirac;
    constexpr std::array ranks{2, 1};
    constexpr std::array weights{.75, .25};
    EXPECT_THROW(Metallic(2, ranks, std::array{.5, .25}, 1, .2, fd, 1),
                 std::invalid_argument);
    EXPECT_THROW(Metallic(2, ranks, std::array{1.25, -.25}, 1, .2, fd, 1),
                 std::invalid_argument);
    EXPECT_THROW(Metallic(2, ranks, std::array{1., double(NAN)}, 1, .2, fd, 1),
                 std::invalid_argument);
    EXPECT_THROW(Metallic(2, std::array{2, 3}, weights, 1, .2, fd, 1),
                 std::invalid_argument);
    EXPECT_THROW(Metallic(2, std::array{2, 1, 1}, weights, 1, .2, fd, 1),
                 std::invalid_argument);
    EXPECT_THROW(Metallic(2, ranks, weights, 4, .2, fd, 1),
                 std::invalid_argument);
    for (double width : {0., -1., double(INFINITY), double(NAN)})
        EXPECT_THROW(Metallic(2, ranks, weights, 1, width, fd, 1),
                     std::invalid_argument);
    for (auto kind : {Smearing::none, Smearing::gaussian})
        EXPECT_THROW(Metallic(2, ranks, weights, 1, .2, kind, 1),
                     std::invalid_argument);
    EXPECT_THROW(
        Metallic(2, ranks, weights, 1, .2, Smearing::methfessel_paxton, 0),
        std::invalid_argument);
}

TEST(Metallic, FillMatchesCpuAcrossSpinsRanksAndGapPlateaus) {
    const std::vector<std::vector<double>> a{{-1, .3}, {-.5, .1, .8}, {7}},
        b{{-.9, .4}, {-.6, .2, .7}, {-7}};
    const std::array weights{.25, .75, 0.};
    auto compare = [&](const auto& alpha, const auto& beta, Smearing kind,
                       int order, double sigma, double target) {
        std::vector<int> ranks;
        std::vector<double> levels, expected;
        double mu, count, entropy;
        auto [fa, fb] = ATV::cpu::gpw::internal::fill_metallic(
            alpha, beta, weights, target, sigma, kind, order, mu, count,
            entropy);
        double spin = 0;
        auto append = [&](const auto& values, const auto& occ) {
            ranks.push_back(values.size());
            levels.insert(levels.end(), values.begin(), values.end());
            expected.insert(expected.end(), occ.begin(), occ.end());
        };
        for (int k = 0; k < 3; ++k) {
            append(alpha[k], fa[k]);
            for (double q : fa[k])
                spin += weights[k] * q;
            if (!beta.empty())
                append(beta[k], fb[k]);
        }
        Metallic device(*std::max_element(ranks.begin(), ranks.end()), ranks,
                        weights, target, sigma, kind, order);
        ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), levels.data(),
                                  levels.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
        device.fill(nullptr, nullptr);
        Filling got;
        ATV_CUDA_CHECK(cudaMemcpy(&got, device.result(), sizeof(got),
                                  cudaMemcpyDeviceToHost));
        ASSERT_EQ(got.status, Filling::success);
        EXPECT_NEAR(got.mu, mu, 1e-10);
        EXPECT_NEAR(got.alpha, spin, 1e-10);
        EXPECT_NEAR(got.beta, count - spin, 1e-10);
        EXPECT_NEAR(got.alpha + got.beta, target, 1e-10);
        EXPECT_NEAR(got.minus_ts, -sigma * entropy, 1e-10);
        ATV_CUDA_CHECK(cudaMemcpy(levels.data(), device.occupations(0),
                                  levels.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < levels.size(); ++i)
            EXPECT_NEAR(levels[i], expected[i], 1e-10);
    };
    compare(a, b, Smearing::fermi_dirac, 1, .2, 2.3);
    compare(a, b, Smearing::methfessel_paxton, 1, .35, 2.2);
    compare(a, b, Smearing::methfessel_paxton, 2, .35, 2.2);
    const std::vector<std::vector<double>> restricted;
    compare(a, restricted, Smearing::fermi_dirac, 1, .001, 2.);
    auto many = a;
    for (int i = 0; i < 620; ++i)
        many[1].push_back(1. + i * .01);
    compare(many, restricted, Smearing::fermi_dirac, 1, .3, 55.);
    compare(many, restricted, Smearing::methfessel_paxton, 1, .3, 55.);
}

TEST(Metallic, FillReportsNonfiniteSpectrumOnDevice) {
    Metallic device(1, std::array{1, 1}, std::array{1.}, 1, .2,
                    Smearing::fermi_dirac, 1);
    int* inactive;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&inactive, sizeof(int)));
    std::unique_ptr<int, decltype(&cudaFree)> guard(inactive, cudaFree);
    ATV_CUDA_CHECK(cudaMemset(inactive, 0, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(device.levels(0), 0, 2 * sizeof(double)));
    device.fill(nullptr, nullptr);
    // A changed alpha level must not publish if the beta solve failed.
    const double trial[] = {-1., NAN};
    ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), trial, sizeof(trial),
                              cudaMemcpyHostToDevice));
    device.fill(nullptr, inactive);
    Filling got;
    ATV_CUDA_CHECK(
        cudaMemcpy(&got, device.result(), sizeof(got), cudaMemcpyDeviceToHost));
    ASSERT_EQ(got.status, Filling::success);
    EXPECT_DOUBLE_EQ(got.mu, 0.);
    EXPECT_DOUBLE_EQ(got.alpha, .5);
    EXPECT_DOUBLE_EQ(got.beta, .5);
    EXPECT_NEAR(got.minus_ts, -.4 * std::log(2.), 1e-14);
    device.fill(nullptr, nullptr);
    ATV_CUDA_CHECK(
        cudaMemcpy(&got, device.result(), sizeof(got), cudaMemcpyDeviceToHost));
    EXPECT_EQ(got.status, Filling::invalid_spectrum);
    double q[2];
    ATV_CUDA_CHECK(cudaMemcpy(q, device.occupations(0), sizeof(q),
                              cudaMemcpyDeviceToHost));
    EXPECT_DOUBLE_EQ(q[0], .5);
    EXPECT_DOUBLE_EQ(q[1], .5);
}

TEST(Metallic, ProjectPublishesSignedMatricesOnlyForSuccessfulActiveTrials) {
    using namespace ATV::cpu::gpw::internal;
    using Z = std::complex<double>;
    const double h = std::sqrt(.5);
    const CplxMatrix C{{Z(h, 0), Z(0, h)}, {Z(0, h), Z(h, 0)}, {Z{}, Z{}}};
    const std::vector<double> eps{-1, 1};
    const auto kind = Smearing::methfessel_paxton;
    auto occ =
        ATV::electronic::fill_occupations(eps, {1., 1.}, 0, 1, kind, 1, 2);
    ASSERT_LT(occ.occ[1], 0);
    auto P = energy_weighted_from_frac(C, {1., 1.}, occ.occ);
    auto W = energy_weighted_from_frac(C, eps, occ.occ);
    Metallic device(3, std::array{2}, std::array{1.}, 2, 1, kind, 1);
    ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), eps.data(), 2 * sizeof(double),
                              cudaMemcpyHostToDevice));
    device.fill(nullptr, nullptr);
    cuDoubleComplex columns[] = {{h, 0}, {0, h}, {0, 0},
                                 {0, h}, {h, 0}, {0, 0}};
    cuDoubleComplex* data;
    ATV_CUDA_CHECK(
        ATV::cuda::device_malloc(&data, 15 * sizeof(*data) + sizeof(int)));
    std::unique_ptr<cuDoubleComplex, decltype(&cudaFree)> guard(data, cudaFree);
    int* inactive = reinterpret_cast<int*>(data + 15);
    ATV_CUDA_CHECK(cudaMemset(inactive, 0, sizeof(int)));
    ATV_CUDA_CHECK(
        cudaMemcpy(data, columns, sizeof(columns), cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    for (bool weighted : {false, true}) {
        device.project(handle, 0, data, weighted, data + 6, nullptr);
        device.project(handle, 0, data, !weighted, data + 6, inactive);
        // Leave W in place when a subsequent P trial fails.
        if (weighted) {
            const double invalid = INFINITY;
            ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), &invalid,
                                      sizeof(double), cudaMemcpyHostToDevice));
            device.fill(nullptr, nullptr);
            device.project(handle, 0, data, false, data + 6, nullptr);
        }
        // For columns (1,i,0) and (i,1,0) divided by sqrt(2), the
        // diagonals are (a+b)/2 and the upper off-diagonal is i(b-a)/2.
        const double a = weighted ? -occ.occ[0] : occ.occ[0];
        const double b = occ.occ[1];
        const double d = (a + b) / 2;
        const Z off(0, (b - a) / 2);
        const Z expected[] = {d, std::conj(off), 0., off, d, 0., 0., 0., 0.};
        cuDoubleComplex got[9];
        ATV_CUDA_CHECK(
            cudaMemcpy(got, data + 6, sizeof(got), cudaMemcpyDeviceToHost));
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                auto v = got[i + 3 * j];
                EXPECT_NEAR(std::abs(Z(v.x, v.y) - expected[i + 3 * j]), 0,
                            1e-12);
                EXPECT_NEAR(std::abs(Z(v.x, v.y) - (weighted ? W : P)(i, j)), 0,
                            1e-12);
            }
    }
    EXPECT_EQ(cublasDestroy(handle), CUBLAS_STATUS_SUCCESS);
}
} // namespace
