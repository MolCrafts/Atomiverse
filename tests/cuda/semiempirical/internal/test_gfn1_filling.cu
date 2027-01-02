/// @file tests/cuda/semiempirical/internal/test_gfn1_filling.cu
/// @brief Restricted filling and density on fixed spectra.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_filling.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace
{
using Filling = ATV::cuda::semiempirical::internal::Gfn1Filling;
class Gfn1Filling : public ::testing::Test
{
  public:
    double* d = nullptr;
    cublasHandle_t blas = nullptr;
    double h[21]{};
    void SetUp() override
    {
        ASSERT_EQ(cudaMalloc(&d, sizeof(h)), cudaSuccess);
        ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
    }
    void TearDown() override
    {
        if (blas)
            cublasDestroy(blas);
        cudaFree(d);
    }
    void fill(int pairs, double kelvin, int unpaired = 0)
    {
        ASSERT_EQ(cudaMemcpy(d, h, 2 * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
        Filling(2, pairs, kelvin, unpaired).fill(d, d + 2, d + 4, nullptr);
        ASSERT_EQ(cudaMemcpy(h, d, 5 * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    }
};
TEST_F(Gfn1Filling, ConstructorRejectsInvalidInputs)
{
    EXPECT_THROW(Filling(2, 1, 300, -1), std::invalid_argument);
    EXPECT_THROW(Filling(2, 1, 300, 2), std::invalid_argument);
    EXPECT_THROW(Filling(2, 3, 0), std::invalid_argument);
    EXPECT_THROW(Filling(2, 1, -1), std::invalid_argument);
    EXPECT_THROW(Filling(2, 1, std::numeric_limits<double>::infinity()), std::invalid_argument);
}
TEST_F(Gfn1Filling, FillResetsEntropyAtIntegerLimits)
{
    fill(1, 300);
    EXPECT_DOUBLE_EQ(h[2], 1);
    EXPECT_DOUBLE_EQ(h[3], 1);
    EXPECT_NEAR(h[4], 4 * std::log(2.), 1e-13);
    for (int p = 0; p <= 2; ++p)
    {
        fill(p, p == 1 ? 0.1 : 300);
        EXPECT_EQ(h[2], p > 0 ? 2 : 0);
        EXPECT_EQ(h[3], p == 2 ? 2 : 0);
        EXPECT_EQ(h[4], 0);
    }
}
TEST_F(Gfn1Filling, FillConservesOneSpinWhenTheOtherIsEmptyOrFull)
{
    // Two degenerate orbitals. Only the spin with one electron contributes
    // entropy, and only above the integer threshold.
    for (int pairs : {0, 1})
    {
        fill(pairs, 0.1, 1);
        EXPECT_EQ(h[2], 1 + pairs);
        EXPECT_EQ(h[3], pairs);
        EXPECT_EQ(h[4], 0);
        fill(pairs, std::nextafter(0.1, 1.), 1);
        EXPECT_DOUBLE_EQ(h[2], pairs + 0.5);
        EXPECT_DOUBLE_EQ(h[3], pairs + 0.5);
        EXPECT_NEAR(h[4], 2 * std::log(2.), 1e-13);
    }
}

TEST_F(Gfn1Filling, FillConservesBothUnequalSpinCounts)
{
    // On four equal levels each alpha occupation is 3/4 and each beta
    // occupation 1/4. A common chemical potential gives the wrong entropy.
    const double eps[4]{};
    ASSERT_EQ(cudaMemcpy(d, eps, sizeof(eps), cudaMemcpyHostToDevice), cudaSuccess);
    Filling(4, 1, 300, 2).fill(d, d + 4, d + 8, nullptr);
    ASSERT_EQ(cudaMemcpy(h, d + 4, 5 * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(h[i], 1., 1e-13);
    EXPECT_NEAR(h[4], -8 * (0.75 * std::log(0.75) + 0.25 * std::log(0.25)), 1e-13);
}

TEST_F(Gfn1Filling, FillFlagsInvalidSpectra)
{
    h[0] = std::numeric_limits<double>::quiet_NaN();
    fill(1, 300);
    EXPECT_FALSE(std::isfinite(h[4]));
    h[0] = 1;
    fill(1, 0);
    EXPECT_FALSE(std::isfinite(h[4]));
}
TEST_F(Gfn1Filling, FillConservesChargeAcrossDegenerateLevels)
{
    const double eps[4] = {-1, -1, -1, -1};
    ASSERT_EQ(cudaMemcpy(d, eps, sizeof(eps), cudaMemcpyHostToDevice), cudaSuccess);
    Filling(4, 1, 300).fill(d, d + 4, d + 8, nullptr);
    ASSERT_EQ(cudaMemcpy(h, d + 4, 5 * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(h[i], 0.5, 1e-13);
}
TEST_F(Gfn1Filling, FillBalancesTailsAcrossBlocks)
{
    constexpr int n = 130;
    double levels[n] = {};
    const double e = ATV::units::kB_ev_per_k * 10000 * ATV::units::kEvInHartree * std::log(3.);
    for (int i = 0; i < n; ++i)
        levels[i] = i < n / 2 ? -e : e;
    double* buffer = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&buffer, (2 * n + 1) * sizeof(double)));
    ATV_CUDA_CHECK(cudaMemcpy(buffer, levels, sizeof(levels), cudaMemcpyHostToDevice));
    Filling fill(n, n / 2, 10000);
    fill.fill(buffer, buffer + n, buffer + 2 * n, nullptr);
    double result[n + 1];
    ATV_CUDA_CHECK(cudaMemcpy(result, buffer + n, sizeof(result), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(result[i], i < n / 2 ? 1.5 : 0.5, 1e-13);
    EXPECT_NEAR(result[n], -2 * n * (0.75 * std::log(0.75) + 0.25 * std::log(0.25)), 1e-12);
    ATV_CUDA_CHECK(cudaFree(buffer));
}

TEST_F(Gfn1Filling, DensityUsesSignedFractionalWeights)
{
    const double e = ATV::units::kB_ev_per_k * 10000 * ATV::units::kEvInHartree * std::log(3.);
    h[0] = -e;
    h[1] = e;
    fill(1, 10000);
    EXPECT_NEAR(h[2], 1.5, 1e-13);
    EXPECT_NEAR(h[3], 0.5, 1e-13);
    const double c[4] = {0.6, 0.8, 0.8, -0.6};
    ASSERT_EQ(cudaMemcpy(d + 5, c, sizeof(c), cudaMemcpyHostToDevice), cudaSuccess);
    Filling f(2, 1, 10000);
    f.density(blas, d + 5, d + 2, nullptr, d + 9, d + 13, nullptr);
    f.density(blas, d + 5, d + 2, d, d + 9, d + 17, nullptr);
    ASSERT_EQ(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(h[14], 0.48, 1e-13);
    EXPECT_NEAR(h[18], -0.96 * e, 1e-13);
    EXPECT_NEAR(h[17], -0.22 * e, 1e-13);
}
TEST_F(Gfn1Filling, ExcessIncludesOffDiagonalOverlapAndSubtractsNeutral)
{
    // One occupied orbital with equal coefficients and S12=1/4.
    // Each column contributes 0.8*(1+1/4)=1 electron.
    const int offsets[] = {0, 1, 2};
    const double values[] = {0.8, 0.8, 0.8, 0.8, 1, 0.25, 0.25, 1, 0, 2};
    auto* bounds = reinterpret_cast<int*>(d + 12);
    ASSERT_EQ(cudaMemcpy(bounds, offsets, sizeof(offsets), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d, values, sizeof(values), cudaMemcpyHostToDevice), cudaSuccess);
    Filling(2, 1, 0).excess(2, bounds, d + 8, d, d + 4, d + 10, nullptr);
    ASSERT_EQ(cudaMemcpy(h, d + 10, 2 * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_DOUBLE_EQ(h[0], 1);
    EXPECT_DOUBLE_EQ(h[1], -1);
}
} // namespace
