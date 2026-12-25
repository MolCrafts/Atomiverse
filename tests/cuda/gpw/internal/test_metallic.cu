#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/gpw/internal/metallic.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>

namespace {
using ATV::cuda::gpw::internal::Filling;
using ATV::cuda::gpw::internal::Metallic;
using ATV::electronic::Smearing;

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
    compare(a, b, Smearing::methfessel_paxton, 2, .35, 2.2);
    const std::vector<std::vector<double>> restricted;
    compare(a, restricted, Smearing::fermi_dirac, 1, .001, 2.);
    auto many = a;
    for (int i = 0; i < 620; ++i)
        many[1].push_back(1. + i * .01);
    compare(many, restricted, Smearing::fermi_dirac, 1, .3, 55.);
}

TEST(Metallic, FillReportsNonfiniteSpectrumOnDevice) {
    Metallic device(1, std::array{1}, std::array{1.}, 1, .2,
                    Smearing::fermi_dirac, 1);
    const double invalid = NAN;
    ATV_CUDA_CHECK(cudaMemcpy(device.levels(0), &invalid, sizeof(double),
                              cudaMemcpyHostToDevice));
    device.fill(nullptr, nullptr);
    Filling got;
    ATV_CUDA_CHECK(
        cudaMemcpy(&got, device.result(), sizeof(got), cudaMemcpyDeviceToHost));
    EXPECT_EQ(got.status, Filling::invalid_spectrum);
}

TEST(Metallic,
     ProjectMatchesSignedComplexCpuContractionsAndFreezesInactiveState) {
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
        cuDoubleComplex got[9];
        ATV_CUDA_CHECK(
            cudaMemcpy(got, data + 6, sizeof(got), cudaMemcpyDeviceToHost));
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                auto v = got[i + 3 * j];
                EXPECT_NEAR(std::abs(Z(v.x, v.y) - (weighted ? W : P)(i, j)), 0,
                            1e-12);
            }
    }
    EXPECT_EQ(cublasDestroy(handle), CUBLAS_STATUS_SUCCESS);
}
} // namespace
