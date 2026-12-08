/// @file tests/cuda/gpw/internal/test_multigrid_transfer.cu
/// @brief Unit tests of `cuda::gpw::internal::MultigridTransferDevice`
///        (cuda/gpw/internal/multigrid_transfer.cuh): spectral `prolong` and
///        `restrict` against CPU `prolong_fft` / `restrict_fft` on even
///        (8 → 16) and odd (15 → 30) grids.
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cuda/gpw/internal/multigrid_transfer.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <utility>
#include <vector>

using ATV::cpu::gpw::prolong_fft;
using ATV::cpu::gpw::restrict_fft;
using ATV::cpu::gpw::UniformGrid;
using ATV::cuda::gpw::internal::CollocateGridDesc;
using ATV::cuda::gpw::internal::MultigridTransferDevice;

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

CollocateGridDesc to_desc(const UniformGrid& g) {
    CollocateGridDesc d;
    for (int i = 0; i < 3; ++i) {
        d.n[i] = g.n[i];
        d.L[i] = g.L[i];
        d.origin[i] = g.origin[i];
    }
    d.periodic = false;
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

std::vector<double> fill_rand(long n, unsigned seed) {
    std::vector<double> v(static_cast<std::size_t>(n));
    unsigned s = seed;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = (s >> 8) / 16777216.0 - 0.5;
    }
    return v;
}

/// (coarse, fine) grid sizes on an 8 Bohr cube: even and odd.
const std::pair<int, int> kGridPairs[] = {{8, 16}, {15, 30}};

} // namespace

TEST(MultigridTransferDevice, ProlongMatchesCpuProlongFft) {
    for (const auto& [coarse_size, fine_size] : kGridPairs) {
        SCOPED_TRACE(fine_size);
        const UniformGrid fine = cubic_grid(fine_size, 8.0);
        const UniformGrid coarse = cubic_grid(coarse_size, 8.0);
        const auto fc = fill_rand(coarse.npts(), 21u);
        const auto cpu_p = prolong_fft(coarse, fine, fc, /*periodic=*/true);

        MultigridTransferDevice xfer(to_desc(coarse), to_desc(fine));
        auto* d_c = static_cast<double*>(
            dmalloc(static_cast<size_t>(coarse.npts()) * sizeof(double)));
        auto* d_f = static_cast<double*>(
            dmalloc(static_cast<size_t>(fine.npts()) * sizeof(double)));
        check_cuda(
            cudaMemcpy(d_c, fc.data(),
                       static_cast<size_t>(coarse.npts()) * sizeof(double),
                       cudaMemcpyHostToDevice),
            "H2D coarse");
        xfer.prolong(d_c, d_f);
        std::vector<double> dev_p(static_cast<std::size_t>(fine.npts()));
        check_cuda(cudaMemcpy(dev_p.data(), d_f,
                              static_cast<size_t>(fine.npts()) * sizeof(double),
                              cudaMemcpyDeviceToHost),
                   "D2H prolong");
        cudaFree(d_c);
        cudaFree(d_f);

        const double peak_p = max_abs(cpu_p);
        EXPECT_LE(max_abs_diff(dev_p, cpu_p),
                  1e-10 * std::max(1.0, peak_p) + 1e-12)
            << "prolong";
    }
}

TEST(MultigridTransferDevice, RestrictMatchesCpuRestrictFft) {
    for (const auto& [coarse_size, fine_size] : kGridPairs) {
        SCOPED_TRACE(fine_size);
        const UniformGrid fine = cubic_grid(fine_size, 8.0);
        const UniformGrid coarse = cubic_grid(coarse_size, 8.0);
        const auto vf = fill_rand(fine.npts(), 7u);
        const auto cpu_r = restrict_fft(fine, coarse, vf, /*periodic=*/true);

        MultigridTransferDevice xfer(to_desc(coarse), to_desc(fine));
        auto* d_c = static_cast<double*>(
            dmalloc(static_cast<size_t>(coarse.npts()) * sizeof(double)));
        auto* d_f = static_cast<double*>(
            dmalloc(static_cast<size_t>(fine.npts()) * sizeof(double)));
        check_cuda(cudaMemcpy(d_f, vf.data(),
                              static_cast<size_t>(fine.npts()) * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "H2D fine");
        xfer.restrict(d_f, d_c);
        std::vector<double> dev_r(static_cast<std::size_t>(coarse.npts()));
        check_cuda(
            cudaMemcpy(dev_r.data(), d_c,
                       static_cast<size_t>(coarse.npts()) * sizeof(double),
                       cudaMemcpyDeviceToHost),
            "D2H restrict");
        cudaFree(d_c);
        cudaFree(d_f);

        const double peak_r = max_abs(cpu_r);
        EXPECT_LE(max_abs_diff(dev_r, cpu_r),
                  1e-10 * std::max(1.0, peak_r) + 1e-12)
            << "restrict";
    }
}
