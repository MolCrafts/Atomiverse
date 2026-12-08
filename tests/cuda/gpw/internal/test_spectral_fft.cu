/// @file tests/cuda/gpw/internal/test_spectral_fft.cu
/// @brief Unit tests of `cuda::gpw::internal::SpectralFftDevice`
///        (cuda/gpw/internal/spectral_fft.cuh): spectral `gradient` and
///        `divergence` against CPU `cpu::gpw::gradient` / `divergence` on a
///        smooth periodic field (Γ small grid).
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/internal/grid_fft.h"
#include "atomiverse/cuda/gpw/internal/spectral_fft.cuh"

#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

using ATV::cpu::gpw::UniformGrid;
using ATV::cuda::gpw::internal::GpwGridDesc;
using ATV::cuda::gpw::internal::SpectralFftDevice;

namespace {

void check_cuda(cudaError_t e, const char* what) {
    ASSERT_EQ(e, cudaSuccess) << what << ": " << cudaGetErrorString(e);
}

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess);
    return p;
}

UniformGrid cubic_grid(int n, double L) {
    UniformGrid g;
    for (int d = 0; d < 3; ++d) {
        g.n[d] = n;
        g.L[d] = L;
        g.origin[d] = 0.0;
    }
    return g;
}

GpwGridDesc to_poisson(const UniformGrid& g) {
    GpwGridDesc d;
    for (int i = 0; i < 3; ++i) {
        d.n[i] = g.n[i];
        d.L[i] = g.L[i];
    }
    return d;
}

double max_abs_diff(const std::vector<double>& a,
                    const std::vector<double>& b) {
    EXPECT_EQ(a.size(), b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

double max_abs(const std::vector<double>& a) {
    double m = 0.0;
    for (double v : a)
        m = std::max(m, std::abs(v));
    return m;
}

/// Smooth periodic field so spectral derivatives are well-defined.
std::vector<double> smooth_field(const UniformGrid& grid) {
    const long ng = grid.npts();
    std::vector<double> f(static_cast<std::size_t>(ng));
    for (long i = 0; i < ng; ++i) {
        double r[3];
        grid.point(i, r);
        f[static_cast<std::size_t>(i)] =
            0.3 * std::cos(2.0 * M_PI * r[0] / grid.L[0])
            + 0.2 * std::sin(2.0 * M_PI * r[1] / grid.L[1])
            + 0.1 * std::cos(4.0 * M_PI * r[2] / grid.L[2]);
    }
    return f;
}

double* upload(const std::vector<double>& host) {
    auto* d = static_cast<double*>(dmalloc(host.size() * sizeof(double)));
    check_cuda(cudaMemcpy(d, host.data(), host.size() * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D");
    return d;
}

std::vector<double> download(const double* d, long n) {
    std::vector<double> host(static_cast<std::size_t>(n));
    check_cuda(cudaMemcpy(host.data(), d,
                          static_cast<size_t>(n) * sizeof(double),
                          cudaMemcpyDeviceToHost),
               "D2H");
    return host;
}

} // namespace

TEST(SpectralFftDevice, GradientMatchesCpuGradient) {
    UniformGrid grid = cubic_grid(16, 8.0);
    const long ng = grid.npts();
    const auto f = smooth_field(grid);
    const auto g_cpu = ATV::cpu::gpw::gradient(grid, f);

    double* d_f = upload(f);
    double* d_gx =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));
    double* d_gy =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));
    double* d_gz =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));

    SpectralFftDevice sp(to_poisson(grid));
    sp.gradient(d_f, d_gx, d_gy, d_gz);
    check_cuda(cudaDeviceSynchronize(), "spectral sync");

    const auto gx = download(d_gx, ng);
    const auto gy = download(d_gy, ng);
    const auto gz = download(d_gz, ng);

    const double peak_g = std::max(
        {max_abs(g_cpu[0]), max_abs(g_cpu[1]), max_abs(g_cpu[2]), 1.0});
    const double tol_g = 1e-10 * peak_g + 1e-12;
    EXPECT_LE(max_abs_diff(gx, g_cpu[0]), tol_g);
    EXPECT_LE(max_abs_diff(gy, g_cpu[1]), tol_g);
    EXPECT_LE(max_abs_diff(gz, g_cpu[2]), tol_g);

    cudaFree(d_f);
    cudaFree(d_gx);
    cudaFree(d_gy);
    cudaFree(d_gz);
}

// Input is the CPU gradient of the smooth field, so the check isolates
// `divergence` from `gradient`.
TEST(SpectralFftDevice, DivergenceMatchesCpuDivergence) {
    UniformGrid grid = cubic_grid(16, 8.0);
    const long ng = grid.npts();
    const auto f = smooth_field(grid);
    const auto g_cpu = ATV::cpu::gpw::gradient(grid, f);
    const std::array<std::vector<double>, 3> v = {g_cpu[0], g_cpu[1], g_cpu[2]};
    const auto div_cpu = ATV::cpu::gpw::divergence(grid, v);

    double* d_vx = upload(v[0]);
    double* d_vy = upload(v[1]);
    double* d_vz = upload(v[2]);
    double* d_div =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));

    SpectralFftDevice sp(to_poisson(grid));
    sp.divergence(d_vx, d_vy, d_vz, d_div);
    check_cuda(cudaDeviceSynchronize(), "spectral sync");

    const auto div = download(d_div, ng);
    const double peak_d = std::max(1.0, max_abs(div_cpu));
    EXPECT_LE(max_abs_diff(div, div_cpu), 1e-10 * peak_d + 1e-12);

    cudaFree(d_vx);
    cudaFree(d_vy);
    cudaFree(d_vz);
    cudaFree(d_div);
}
