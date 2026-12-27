/// @file tests/cuda/gpw/internal/test_poisson_fft.cu
/// @brief Unit tests of `cuda::gpw::internal::PoissonFftDevice`
///        (cuda/gpw/internal/poisson_fft.cuh): `solve()` against the
///        same-settings CPU `solve_poisson` for plane waves and for a
///        water-like multi-centre Gaussian density, against the closed form on
///        an odd grid, and for a constant density. Not a full GPW SCF product.
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/mt_poisson.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"
#include "atomiverse/cuda/gpw/internal/poisson_fft.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

using ATV::cpu::gpw::PoissonResult;
using ATV::cpu::gpw::solve_poisson;
using ATV::cpu::gpw::UniformGrid;
using ATV::cuda::gpw::internal::GpwGridDesc;
using ATV::cuda::gpw::internal::PoissonFftDevice;

namespace {

UniformGrid cubic_grid(int n, double L) {
    UniformGrid g;
    for (int d = 0; d < 3; ++d) {
        g.n[d] = n;
        g.L[d] = L;
        g.origin[d] = 0.0;
    }
    return g;
}

GpwGridDesc to_desc(const UniformGrid& g) {
    GpwGridDesc d;
    for (int i = 0; i < 3; ++i) {
        d.n[i] = g.n[i];
        d.L[i] = g.L[i];
    }
    return d;
}

struct Gvec {
    double g[3];
    double g2;
};
Gvec gvec(const UniformGrid& grid, const int k[3]) {
    Gvec out;
    out.g2 = 0.0;
    for (int d = 0; d < 3; ++d) {
        out.g[d] = 2.0 * M_PI * k[d] / grid.L[d];
        out.g2 += out.g[d] * out.g[d];
    }
    return out;
}

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": "
                                 + cudaGetErrorString(e));
}

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, bytes), "cudaMalloc");
    return p;
}

/// Device solve with host V + e_H mirrors. `d_rho` and `d_v` are distinct.
struct DeviceSolve {
    std::vector<double> v;
    double e_hartree = 0.0;
};

DeviceSolve run_device(const UniformGrid& grid, const std::vector<double>& rho,
                       bool nonperiodic = false) {
    const long ng = grid.npts();
    if (static_cast<long>(rho.size()) != ng)
        throw std::runtime_error("run_device: rho size mismatch");

    auto* d_rho =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));
    auto* d_v =
        static_cast<double*>(dmalloc(static_cast<size_t>(ng) * sizeof(double)));
    check_cuda(cudaMemcpy(d_rho, rho.data(),
                          static_cast<size_t>(ng) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D rho");

    PoissonFftDevice solver(to_desc(grid), nullptr, nonperiodic);
    solver.solve(d_rho, d_v);
    check_cuda(cudaDeviceSynchronize(), "sync after solve");

    DeviceSolve out;
    out.v.resize(static_cast<std::size_t>(ng));
    check_cuda(cudaMemcpy(out.v.data(), d_v,
                          static_cast<size_t>(ng) * sizeof(double),
                          cudaMemcpyDeviceToHost),
               "D2H v");
    check_cuda(cudaMemcpy(&out.e_hartree, solver.last_e_hartree_device(),
                          sizeof(double), cudaMemcpyDeviceToHost),
               "D2H e");

    cudaFree(d_rho);
    cudaFree(d_v);
    return out;
}

} // namespace

TEST(PoissonFftDevice, SolveResolvesHighestSineModeOnOddGrid) {
    const UniformGrid grid = cubic_grid(15, 9.4);
    const double g = 2 * M_PI * 7 / grid.L[2];
    std::vector<double> rho(grid.npts()), potential(grid.npts());
    for (long i = 0; i < grid.npts(); ++i) {
        double r[3];
        grid.point(i, r);
        potential[i] = std::sin(g * r[2]);
        rho[i] = g * g * potential[i] / (4 * M_PI);
    }
    const auto device = run_device(grid, rho);
    double error = 0.0;
    for (std::size_t i = 0; i < potential.size(); ++i)
        error = std::max(error, std::abs(device.v[i] - potential[i]));
    EXPECT_LT(error, 1e-12);
}

// Superposition of two plane waves on different axes, V=cos(G·r) and
// ρ=(|G|²/4π)V per wave → CUDA matches CPU V and e_H, and e_H is positive.
TEST(PoissonFftDevice, SolveMatchesCpuForPlaneWaveSuperposition) {
    // The larger grid needs multiple blocks to combine the energy partials.
    for (int side : {20, 45}) {
        UniformGrid grid = cubic_grid(side, 12.0);
        const int k1[3] = {1, 0, 0};
        const int k2[3] = {0, 2, 0};
        const Gvec G1 = gvec(grid, k1);
        const Gvec G2 = gvec(grid, k2);
        const long ng = grid.npts();
        std::vector<double> rho(static_cast<std::size_t>(ng));
        for (long i = 0; i < ng; ++i) {
            double r[3];
            grid.point(i, r);
            const double p1 = G1.g[0] * r[0] + G1.g[1] * r[1] + G1.g[2] * r[2];
            const double p2 = G2.g[0] * r[0] + G2.g[1] * r[1] + G2.g[2] * r[2];
            rho[static_cast<std::size_t>(i)] =
                (G1.g2 / (4.0 * M_PI)) * std::cos(p1)
                + 0.5 * (G2.g2 / (4.0 * M_PI)) * std::cos(p2);
        }
        PoissonResult cpu = solve_poisson(grid, rho);
        DeviceSolve dev = run_device(grid, rho);
        double max_dv = 0.0;
        for (long i = 0; i < ng; ++i)
            max_dv = std::max(max_dv,
                              std::abs(dev.v[static_cast<std::size_t>(i)]
                                       - cpu.v_r[static_cast<std::size_t>(i)]));
        EXPECT_LT(max_dv, 1e-10) << "max |V_cuda - V_cpu|";
        EXPECT_NEAR(dev.e_hartree, cpu.e_hartree,
                    1e-12 * std::max(1.0, std::abs(cpu.e_hartree)));
        EXPECT_GT(dev.e_hartree, 0.0);
    }
}

// Constant density is pure G=0 → V==0, e_H==0 on both backends.
TEST(PoissonFftDevice, SolveZeroesConstantDensity) {
    UniformGrid grid = cubic_grid(12, 8.0);
    std::vector<double> rho(static_cast<std::size_t>(grid.npts()), 0.37);
    PoissonResult cpu = solve_poisson(grid, rho);
    DeviceSolve dev = run_device(grid, rho);
    for (double v : dev.v)
        EXPECT_NEAR(v, 0.0, 1e-10);
    EXPECT_NEAR(dev.e_hartree, 0.0, 1e-10);
    EXPECT_NEAR(dev.e_hartree, cpu.e_hartree, 1e-12);
}

// Water-like three Gaussian centers in a cubic cell — Hartree energy vs CPU.
// Twin: Γ water density class (O + 2 H s-Gaussians), not full GPW SCF energy.
TEST(PoissonFftDevice, SolveMatchesCpuForWaterLikeGaussianDensity) {
    // Cell ~ water vacuum box class (Bohr); modest grid for unit timeout.
    UniformGrid grid = cubic_grid(24, 12.0);
    const long ng = grid.npts();
    std::vector<double> rho(static_cast<std::size_t>(ng), 0.0);

    // Approximate water geometry (Bohr) shifted into the cell interior.
    struct Center {
        double c[3];
        double alpha;
        double amp;
    };
    const double half_angle = 0.5 * 104.5 * M_PI / 180.0;
    const double rOH = 1.43;
    const Center centers[] = {
        {{6.0, 6.0, 6.0}, 1.0, 8.0}, // O-like
        {{6.0 + rOH * std::cos(half_angle), 6.0 + rOH * std::sin(half_angle),
          6.0},
         0.5,
         1.0}, // H
        {{6.0 + rOH * std::cos(-half_angle), 6.0 + rOH * std::sin(-half_angle),
          6.0},
         0.5,
         1.0}, // H
    };

    for (long i = 0; i < ng; ++i) {
        double r[3];
        grid.point(i, r);
        double s = 0.0;
        for (const auto& cn : centers) {
            double d2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                double dx = r[d] - cn.c[d];
                dx -= grid.L[d] * std::round(dx / grid.L[d]);
                d2 += dx * dx;
            }
            s += cn.amp * std::exp(-cn.alpha * d2);
        }
        rho[static_cast<std::size_t>(i)] = s;
    }

    // Neutralize mean density so G=0 drop does not dominate the comparison
    // (periodic Poisson convention). Same on both backends.
    double mean = 0.0;
    for (double x : rho)
        mean += x;
    mean /= static_cast<double>(ng);
    for (double& x : rho)
        x -= mean;

    PoissonResult cpu = solve_poisson(grid, rho);
    DeviceSolve dev = run_device(grid, rho);

    double max_dv = 0.0;
    for (long i = 0; i < ng; ++i)
        max_dv =
            std::max(max_dv, std::abs(dev.v[static_cast<std::size_t>(i)]
                                      - cpu.v_r[static_cast<std::size_t>(i)]));
    // cuFFT vs FFTW: not bit-identical; tight absolute bar for this grid size.
    EXPECT_LT(max_dv, 1e-9) << "max |V_cuda - V_cpu| water-like";
    EXPECT_NEAR(dev.e_hartree, cpu.e_hartree,
                1e-10 * std::max(1.0, std::abs(cpu.e_hartree)));
    EXPECT_GT(std::abs(cpu.e_hartree), 1e-8); // non-trivial twin
}

TEST(PoissonFftDevice, SolveMatchesIsolatedChargedDensityOnOddFastAxis) {
    const UniformGrid grid{{16, 20, 15}, {10., 11., 9.}};
    std::vector<double> rho(grid.npts());
    for (long i = 0; i < grid.npts(); ++i) {
        double r[3];
        grid.point(i, r);
        const double x = r[0] - 4.3, y = r[1] - 5.6, z = r[2] - 4.1;
        rho[i] = std::exp(-x * x - 2 * y * y - 3 * z * z);
    }
    const auto cpu = ATV::cpu::gpw::solve_poisson_mt(grid, rho);
    const auto gpu = run_device(grid, rho, true);
    EXPECT_NEAR(gpu.e_hartree, cpu.e_hartree, 1e-12 * std::abs(cpu.e_hartree));
    for (std::size_t i = 0; i < rho.size(); ++i)
        ASSERT_NEAR(gpu.v[i], cpu.v_r[i], 1e-12 * std::abs(cpu.v_r[i])) << i;
}

TEST(PoissonFftDevice, SolveRetainsIsolatedZeroModeForConstantDensity) {
    const UniformGrid grid{{12, 14, 16}, {9., 10., 11.}};
    constexpr double density = 0.25;
    const double dc = ATV::cpu::gpw::internal::mt_multiplier(grid).front();
    ASSERT_GT(dc, 0.);
    const auto gpu =
        run_device(grid, std::vector<double>(grid.npts(), density), true);
    const double potential = dc * density;
    const double energy =
        0.5 * grid.weight() * grid.npts() * density * potential;
    EXPECT_NEAR(gpu.e_hartree, energy, 1e-12 * energy);
    for (double v : gpu.v)
        ASSERT_NEAR(v, potential, 1e-12 * potential);
}
