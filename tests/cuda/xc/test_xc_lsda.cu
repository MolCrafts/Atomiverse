/// @file tests/cuda/xc/test_xc_lsda.cu
/// @brief Unit tests of the device LSDA kernels of cuda/xc/xc_lsda.cuh:
///        `xc_lsda_pw_grid` and `xc_lsda_spin_grid` against the CPU point
///        functional `evaluate_xc(XCType::LSDA)` (Slater exchange + VWN5
///        correlation, rho < 1e-12 cutoff), and the fixed-tree `xc_energy`
///        reduction against a host Kahan sum.
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/xc/xc_lsda.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <vector>

using ATV::cpu::xc::evaluate_xc;
using ATV::cpu::xc::XCType;
using ATV::cuda::xc::kXcEnergyPartials;
using ATV::cuda::xc::internal::xc_lsda_pw_grid;

namespace {
void* dmalloc(size_t bytes) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess);
    return p;
}

// CPU reference energies are converted to the independent CUDA kernel
// per-electron test currency; the CPU product kernel returns energy per volume.
// Host reference: exactly what XCBuilder::step(ws, LSDA) computes per point.
void host_ref(XCType type, double rho, double& vxc, double& exc) {
    if (rho < 1e-12) {
        vxc = 0.0;
        exc = 0.0;
        return;
    }
    auto out = evaluate_xc(type, rho / 2.0, rho / 2.0);
    vxc = out.vrho_alpha;
    exc = out.energy_density / rho;
}

// Random density, its device LSDA energy density and the buffers `xc_energy`
// needs; shared by the two `xc_energy` tests.
struct EnergyCase {
    static constexpr int nr = 5000;
    static constexpr double dV = 0.0137; // arbitrary Ω/nr
    std::vector<double> rho;
    double* d_rho = nullptr;
    double* d_vxc = nullptr;
    double* d_exc = nullptr;
    double* d_E = nullptr;
    double* d_scratch = nullptr;

    EnergyCase() : rho(nr) {
        std::mt19937 rng(2024);
        std::uniform_real_distribution<double> dist(1e-3, 5.0);
        for (int i = 0; i < nr; ++i)
            rho[i] = dist(rng);
        d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
        d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
        d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
        d_E = static_cast<double*>(dmalloc(sizeof(double)));
        d_scratch =
            static_cast<double*>(dmalloc(kXcEnergyPartials * sizeof(double)));
        cudaMemcpy(d_rho, rho.data(), nr * sizeof(double),
                   cudaMemcpyHostToDevice);
        xc_lsda_pw_grid(XCType::LSDA, d_rho, d_vxc, d_exc, nr);
    }
    EnergyCase(const EnergyCase&) = delete;
    EnergyCase& operator=(const EnergyCase&) = delete;
    ~EnergyCase() {
        cudaFree(d_rho);
        cudaFree(d_vxc);
        cudaFree(d_exc);
        cudaFree(d_E);
        cudaFree(d_scratch);
    }

    // One `xc_energy` launch on the stored density; returns the device scalar.
    double energy() {
        ATV::cuda::xc::xc_energy(d_rho, d_exc, nr, dV, d_E, d_scratch);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        double E = 0;
        cudaMemcpy(&E, d_E, sizeof(double), cudaMemcpyDeviceToHost);
        return E;
    }
};
} // namespace

TEST(XcLsda, XcLsdaGridMatchesLibxcAtVacuumBoundary) {
    // PySCF 2.15.1 / libxc 7.2.2, regressions/scf/rks/water_lsda.json.
    const double rho[] = {1e-16, 1e-15, 1e-14};
    const double potential[] = {0, -8.805361364697336e-06,
                                -4.008572357053007e-05};
    const double energy[] = {0, -6.612341540046649e-21, -3.009057492787764e-19};
    auto* data = static_cast<double*>(dmalloc(3 * sizeof(rho)));
    ASSERT_EQ(cudaMemcpy(data, rho, sizeof(rho), cudaMemcpyHostToDevice),
              cudaSuccess);
    ATV::cuda::xc::xc_lsda_grid(data, data + 3, data + 6, 3);
    double result[6];
    ASSERT_EQ(
        cudaMemcpy(result, data + 3, sizeof(result), cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaFree(data);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(result[i], potential[i], 1e-12);
        EXPECT_NEAR(result[i + 3], energy[i] / rho[i], 1e-12);
    }
}

TEST(XcLsda, XcLsdaGridMatchesCpuEvaluateXc) {
    // Density sweep: sub-cutoff, tiny, and a realistic range up to ~10.
    std::vector<double> rho;
    rho.push_back(0.0);
    rho.push_back(1e-14); // below cutoff → zero
    rho.push_back(5e-13); // below cutoff
    rho.push_back(1e-12); // at cutoff (not < 1e-12 → evaluated)
    for (int i = 0; i < 200; ++i) {
        // log-spaced 1e-10 … 10
        double t = static_cast<double>(i) / 199.0;
        rho.push_back(std::pow(10.0, -10.0 + 11.0 * t));
    }
    const int nr = static_cast<int>(rho.size());

    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    ASSERT_EQ(cudaMemcpy(d_rho, rho.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    for (auto type : {XCType::LSDA, XCType::PZ81}) {
        SCOPED_TRACE(static_cast<int>(type));
        xc_lsda_pw_grid(type, d_rho, d_vxc, d_exc, nr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<double> vxc(nr), exc(nr);
        ASSERT_EQ(cudaMemcpy(vxc.data(), d_vxc, nr * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(exc.data(), d_exc, nr * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        double max_vxc_err = 0, max_exc_err = 0;
        for (int i = 0; i < nr; ++i) {
            double ref_vxc, ref_exc;
            host_ref(type, rho[i], ref_vxc, ref_exc);
            // Relative-aware tolerance: values range ~1e-3 … few Hartree. The
            // residual spread is libdevice vs libm log/atan2/pow, ≲ 1 ulp each.
            double tv = 1e-12 * std::fmax(1.0, std::abs(ref_vxc));
            double te = 1e-12 * std::fmax(1.0, std::abs(ref_exc));
            max_vxc_err =
                std::max(max_vxc_err, std::abs(vxc[i] - ref_vxc) - tv);
            max_exc_err =
                std::max(max_exc_err, std::abs(exc[i] - ref_exc) - te);
            EXPECT_NEAR(vxc[i], ref_vxc, tv)
                << "vxc mismatch at rho=" << rho[i];
            EXPECT_NEAR(exc[i], ref_exc, te)
                << "exc mismatch at rho=" << rho[i];
        }
        // Aggregate margins (negative ⇒ all points within tolerance).
        EXPECT_LE(max_vxc_err, 0.0);
        EXPECT_LE(max_exc_err, 0.0);
    }

    cudaFree(d_rho);
    cudaFree(d_vxc);
    cudaFree(d_exc);
}

// The device kernel must be VWN5, not the PW92 that PBE uses as its LSDA
// base. The two disagree by ~1e-4 Ha at valence densities, so a regression to
// PW92 would sail past a 1e-12 test written against evaluate_xc(PBE, ...).
TEST(XcLsda, XcLsdaGridDiffersFromPw92Correlation) {
    const std::vector<double> rho = {0.005, 0.05, 0.5, 2.0};
    const int nr = static_cast<int>(rho.size());
    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    cudaMemcpy(d_rho, rho.data(), nr * sizeof(double), cudaMemcpyHostToDevice);

    xc_lsda_pw_grid(XCType::LSDA, d_rho, d_vxc, d_exc, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> exc(nr);
    cudaMemcpy(exc.data(), d_exc, nr * sizeof(double), cudaMemcpyDeviceToHost);

    double max_gap = 0;
    for (int i = 0; i < nr; ++i) {
        // PBE at sigma = 0 is Slater + PW92 — the functional this kernel used
        // to implement.
        const double exc_pw92 =
            evaluate_xc(XCType::PBE, rho[i] / 2.0, rho[i] / 2.0).energy_density
            / rho[i];
        max_gap = std::max(max_gap, std::abs(exc[i] - exc_pw92));
    }
    EXPECT_GT(max_gap, 1e-6) << "device eps_xc is indistinguishable from the "
                                "PW92 (PBE sigma=0) branch";
}

// E_xc = dV·Σ ρ·exc matches a host Kahan-summed reference. The device
// reduction is a fixed-geometry tree, so the only spread is tree-vs-serial
// summation of identical per-point values.
TEST(XcLsda, XcEnergyMatchesHostKahanSum) {
    EnergyCase c;
    const double E_dev = c.energy();

    // Host reference: same exc per point (via CPU evaluate_xc), Kahan sum.
    double sum = 0, comp = 0;
    for (int i = 0; i < EnergyCase::nr; ++i) {
        double vxc, exc;
        host_ref(XCType::LSDA, c.rho[i], vxc, exc);
        double y = c.rho[i] * exc - comp;
        double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    double E_ref = sum * EnergyCase::dV;

    // Tightened from 1e-10 now that the reduction is a deterministic tree
    // rather than an atomicAdd race.
    EXPECT_NEAR(E_dev, E_ref, 1e-13 * std::abs(E_ref));
}

// Bitwise reproducibility: same input, same fixed grid, same bits.
TEST(XcLsda, XcEnergyIsBitwiseReproducible) {
    EnergyCase c;
    const double E_dev = c.energy();
    const double E_again = c.energy();
    EXPECT_EQ(E_dev, E_again);
}

// Collinear LSDA: device vs evaluate_xc(LSDA, ρ_α, ρ_β) over a (ρ, ζ) grid.
TEST(XcLsda, XcLsdaSpinGridMatchesCpuEvaluateXc) {
    std::vector<double> rho_a, rho_b;
    // Sub-cutoff total
    rho_a.push_back(0.0);
    rho_b.push_back(0.0);
    rho_a.push_back(1e-14);
    rho_b.push_back(1e-14);
    // Polarized and unpolarized valence densities
    const double rhos[] = {1e-4, 1e-3, 0.01, 0.05, 0.2, 0.5, 1.0, 2.0};
    const double zetas[] = {0.0, 0.2, 0.5, 0.8, 0.99, -0.3, -0.7};
    for (double r : rhos) {
        for (double z : zetas) {
            // ζ = (ρa − ρb)/ρ  ⇒  ρa = ρ(1+ζ)/2, ρb = ρ(1−ζ)/2
            rho_a.push_back(r * (1.0 + z) * 0.5);
            rho_b.push_back(r * (1.0 - z) * 0.5);
        }
    }
    // One fully polarized limit (β floored by correlation)
    rho_a.push_back(0.4);
    rho_b.push_back(0.0);
    for (double majority : {1e-12, 3e-9, 1e-5, 0.4, 2.0}) {
        for (double minority : {0., -0.03 * majority}) {
            rho_a.insert(rho_a.end(), {majority, minority});
            rho_b.insert(rho_b.end(), {minority, majority});
        }
    }

    const int nr = static_cast<int>(rho_a.size());
    auto* d_ra = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_rb = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_va = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vb = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    ASSERT_EQ(cudaMemcpy(d_ra, rho_a.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rb, rho_b.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    for (auto type : {XCType::LSDA, XCType::PZ81}) {
        SCOPED_TRACE(static_cast<int>(type));
        ATV::cuda::xc::xc_lsda_spin_grid(type, d_ra, d_rb, d_va, d_vb, d_exc,
                                         nr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<double> va(nr), vb(nr), exc(nr);
        cudaMemcpy(va.data(), d_va, nr * sizeof(double),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(vb.data(), d_vb, nr * sizeof(double),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(exc.data(), d_exc, nr * sizeof(double),
                   cudaMemcpyDeviceToHost);

        // An empty or negative channel continues the CPU boundary point linearly
        // (electronic/vwn5_endpoint.h): e = e(a, 0) + min(m, 0) v_m(a, 0). The
        // reference is CPU evaluate_xc at the boundary; the majority potential of
        // a negative minority is the central difference of that continuation.
        const auto continued = [type](double majority, double minority) {
            const auto edge = evaluate_xc(type, majority, 0.0);
            return edge.energy_density
                   + std::min(minority, 0.0) * edge.vrho_beta;
        };
        for (int i = 0; i < nr; ++i) {
            double ra = std::max(0.0, rho_a[i]);
            double rb = std::max(0.0, rho_b[i]);
            double ref_va = 0, ref_vb = 0, ref_exc = 0;
            double fd_slack = 0;
            if (ra + rb >= 1e-12 && (ra == 0 || rb == 0)) {
                const bool alpha_major = ra > 0;
                const double majority = ra + rb;
                const double minority = alpha_major ? rho_b[i] : rho_a[i];
                const auto edge = evaluate_xc(type, majority, 0.0);
                double v_major = edge.vrho_alpha;
                if (minority < 0) {
                    // Central difference, or forward where the lower sample
                    // would fall below the 1e-12 vacuum cutoff.
                    const double h = 1e-4 * majority;
                    const bool central = majority - h >= 1e-12;
                    const double lower = central ? majority - h : majority;
                    v_major = (continued(majority + h, minority)
                               - continued(lower, minority))
                              / (majority + h - lower);
                    fd_slack = central
                                   ? 1e-6 * std::fmax(1.0, std::abs(v_major))
                                   : 1e-3 * std::abs(v_major) + 1e-12;
                }
                ref_va = alpha_major ? v_major : edge.vrho_beta;
                ref_vb = alpha_major ? edge.vrho_beta : v_major;
                ref_exc = continued(majority, minority) / majority;
            } else if (ra + rb >= 1e-12) {
                auto out = evaluate_xc(type, ra, rb);
                ref_va = out.vrho_alpha;
                ref_vb = out.vrho_beta;
                ref_exc = out.energy_density / (ra + rb);
            }
            const double t = 1e-12 * std::fmax(1.0, std::abs(ref_exc));
            const double ta =
                std::fmax(1e-12 * std::fmax(1.0, std::abs(ref_va)),
                          rho_a[i] > 0 ? fd_slack : 0.0);
            const double tb =
                std::fmax(1e-12 * std::fmax(1.0, std::abs(ref_vb)),
                          rho_b[i] > 0 ? fd_slack : 0.0);
            EXPECT_NEAR(exc[i], ref_exc, t)
                << "exc at ra=" << rho_a[i] << " rb=" << rho_b[i];
            EXPECT_NEAR(va[i], ref_va, ta)
                << "vxc_a at ra=" << rho_a[i] << " rb=" << rho_b[i];
            EXPECT_NEAR(vb[i], ref_vb, tb)
                << "vxc_b at ra=" << rho_a[i] << " rb=" << rho_b[i];
        }

        // ζ = 0 must reproduce the restricted kernel (v_a == v_b).
        for (int i = 0; i < nr; ++i) {
            if (std::abs(rho_a[i] - rho_b[i]) < 1e-18
                && rho_a[i] + rho_b[i] > 1e-12)
                EXPECT_NEAR(va[i], vb[i], 1e-14);
        }
    }
    cudaFree(d_ra);
    cudaFree(d_rb);
    cudaFree(d_va);
    cudaFree(d_vb);
    cudaFree(d_exc);
}

// The sub-cutoff points must be exactly zero (cutoff branch).
TEST(XcLsda, XcLsdaGridReturnsExactZeroBelowCutoff) {
    std::vector<double> rho = {0.0, 1e-14, 5e-13, 9.99e-13};
    const int nr = static_cast<int>(rho.size());
    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    cudaMemcpy(d_rho, rho.data(), nr * sizeof(double), cudaMemcpyHostToDevice);

    for (auto type : {XCType::LSDA, XCType::PZ81}) {
        SCOPED_TRACE(static_cast<int>(type));
        xc_lsda_pw_grid(type, d_rho, d_vxc, d_exc, nr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<double> vxc(nr), exc(nr);
        cudaMemcpy(vxc.data(), d_vxc, nr * sizeof(double),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(exc.data(), d_exc, nr * sizeof(double),
                   cudaMemcpyDeviceToHost);
        for (int i = 0; i < nr; ++i) {
            EXPECT_EQ(vxc[i], 0.0);
            EXPECT_EQ(exc[i], 0.0);
        }
    }
    cudaFree(d_rho);
    cudaFree(d_vxc);
    cudaFree(d_exc);
}
