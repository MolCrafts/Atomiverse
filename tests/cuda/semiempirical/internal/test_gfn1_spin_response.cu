/// @file tests/cuda/semiempirical/internal/test_gfn1_spin_response.cu
/// @brief Analytic fixed-population response on small orbital spectra.
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_spin_response.cuh"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using Response = ATV::cuda::semiempirical::internal::Gfn1SpinResponse;
class Gfn1SpinResponse : public ::testing::Test
{
  public:
    struct Data
    {
        int offsets[5] = {0, 1, 2, 3, 4};
        int first[3] = {0, 2, 4};
        int atom[4] = {0, 0, 1, 1};
        double c[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        double eps[4] = {0, 0, std::log(6.), std::log(6.)};
        double alpha[4] = {.9, .9, .6, .6};
        double beta[4] = {.4, .4, .1, .1};
        double gamma[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        double cubic[2] = {0.25, -0.25};
        double q[4] = {0.25, 0.25, -0.25, -0.25};
        double out[4] = {0.30, 0.30, -0.30, -0.30};
    } host{}, *device = nullptr;
    cublasHandle_t blas{};

    void SetUp() override
    {
        ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Data)));
        ATV::cuda::check_blas(cublasCreate(&blas));
    }
    void TearDown() override
    {
        cublasDestroy(blas);
        cudaFree(device);
    }

    void compute(Response& response, double* chi)
    {
        ATV_CUDA_CHECK(cudaMemcpy(device, &host, sizeof(Data), cudaMemcpyHostToDevice));
        const double* result = response.susceptibility(blas, nullptr, device->offsets, device->c, device->c,
                                                       device->eps, device->alpha, device->beta);
        ATV_CUDA_CHECK(cudaMemcpy(chi, result, 16 * sizeof(double), cudaMemcpyDeviceToHost));
    }
};

TEST_F(Gfn1SpinResponse, SusceptibilityProjectsEachSpinCountBeforeSumming)
{
    // Width 1 Eh, two doublets separated by log(6) Eh. The fixed counts
    // 3 and 1 give opposite slopes (.09, .09, .24, .24) and its reversal.
    Response response(4, {4, device->first, device->atom}, 1.);
    double chi[16]{};
    compute(response, chi);
    const double cross = 2. * .09 * .24 / .66;
    const double same = (.09 * .09 + .24 * .24) / .66;
    for (int j = 0; j < 4; ++j)
    {
        for (int i = j; i < 4; ++i)
            EXPECT_NEAR(chi[i + j * 4], (i == j ? .33 : 0.) - (i / 2 == j / 2 ? same : cross), 1e-14);
    }
    response.solve(blas, nullptr, device->gamma, device->cubic, device->q, device->out);
    double step[4]{};
    int status = -1;
    ATV_CUDA_CHECK(cudaMemcpy(step, response.step(), sizeof(step), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&status, response.status(), sizeof(status), cudaMemcpyDeviceToHost));
    ASSERT_EQ(status, 0);
    // For the contrast (+,+,-,-), -chi has eigenvalue 4*cross, and
    // gamma plus the atomic cubic derivative has eigenvalue 1.5.
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(step[i], (i < 2 ? .05 : -.05) / (1. + 6. * cross), 1e-14);
}

TEST_F(Gfn1SpinResponse, SusceptibilityIncludesRotationsAcrossAndWithinDegenerateLevels)
{
    Response response(4, {4, device->first, device->atom}, 1.);
    for (int j : {1, 2})
    {
        host = Data{};
        // Rotate orbitals 0 and j by 45 degrees. Both diagonal populations
        // are equal on the two sites, so only the transition contributes
        // to their contrast. At degeneracy use the summed Fermi slope.
        host.c[0] = host.c[5 * j] = host.c[j] = std::sqrt(.5);
        host.c[4 * j] = -host.c[0];
        double chi[16]{};
        compute(response, chi);
        EXPECT_NEAR(chi[0] - chi[j], j == 1 ? .33 : .6 / std::log(6.), 1e-14);
    }
}
TEST_F(Gfn1SpinResponse, CorrectPreservesSpinCountsThroughSecondOrder)
{
    // Two degenerate pairs as above. Opposite 0.1 Eh shifts in the first
    // pair give zero first-order chemical shifts. The quadratic terms
    // f''/2 there are -.036 and .024. Each spin redistributes its trace
    // in proportion to its own slopes before the second linear solve.
    Response response(4, {4, device->first, device->atom}, 1.);
    host.cubic[0] = host.cubic[1] = 0.;
    for (int i = 0; i < 4; ++i)
        host.out[i] = host.q[i];
    host.out[0] += .133;
    host.out[1] -= .133;
    const double cross = 2. * .09 * .24 / .66;
    const double change = .01 * (-.036 * .48 + .024 * .18) / (.66 * (1. + 4. * cross));
    for (bool rotate : {false, true})
    {
        if (rotate)
        {
            host.c[0] = host.c[5] = host.c[1] = std::sqrt(.5);
            host.c[4] = -host.c[0];
        }
        double chi[16]{};
        compute(response, chi);
        response.solve(blas, nullptr, device->gamma, device->cubic, device->q, device->out);
        response.correct(blas, nullptr, device->offsets, device->offsets, device->cubic, device->c, device->c,
                         device->eps, device->alpha, device->beta);
        double step[4]{};
        ATV_CUDA_CHECK(cudaMemcpy(step, response.step(), sizeof(step), cudaMemcpyDeviceToHost));
        EXPECT_NEAR(step[0], .1 + change, 1e-14);
        EXPECT_NEAR(step[1], -.1 + change, 1e-14);
        EXPECT_NEAR(step[2], -change, 1e-14);
        EXPECT_NEAR(step[3], -change, 1e-14);
    }
}
} // namespace
