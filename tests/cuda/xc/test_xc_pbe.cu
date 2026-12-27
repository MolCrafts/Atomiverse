/// @file tests/cuda/xc/test_xc_pbe.cu
/// @brief Unit tests of the device PBE-family kernels of cuda/xc/xc_pbe.cuh.
///
/// `xc_pbe_grid` is compared with the CPU per-point XC that
/// `cpu::pw::internal::XCBuilder::step(ws, XCType::PBE)` evaluates:
/// evaluate_xc(PBE, rho/2, rho/2, sigma/4, sigma/4, sigma/4) with
/// sigma = |grad rho|^2, plus the flux assembly
/// flux_d = (vsigma_aa + 0.5 vsigma_ab) * grad_d, with the rho < 1e-12
/// cutoff. `xc_pbe_spin_grid` is compared with
/// evaluate_xc(PBE, ρ_α, ρ_β, σ_αα, σ_αβ, σ_ββ) plus the spin flux assembly
/// of XCBuilder::step_spin (default PositivePart policy, and the GPW
/// RawFunctional point contract), and with finite differences of its own
/// energy.
/// Closed-shell tolerances mirror the LDA parity test: 1e-12 * max(1, |ref|)
/// absorbing the libdevice-vs-libm transcendental spread (PBE chains ~10
/// pow/exp/log per point).
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using ATV::cpu::xc::evaluate_xc;
using ATV::cpu::xc::XCType;
using ATV::cuda::xc::SpinDensityPolicy;
using ATV::cuda::xc::xc_pbe_grid;
using ATV::cuda::xc::xc_pbe_spin_grid;

namespace {

void* dmalloc(size_t bytes) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess);
    return p;
}

/// CPU reference energies are converted to the independent CUDA kernel
// per-electron test currency; the CPU product kernel returns energy per volume.
// Host reference: exactly what XCBuilder::step(ws, PBE)'s grid loop
/// computes per point from rho and the spectral gradient.
void host_ref_closed(XCType type, double rho, double gx, double gy, double gz,
                     double& vxc, double& exc, double& fx, double& fy,
                     double& fz) {
    if (rho < 1e-12) {
        vxc = exc = fx = fy = fz = 0.0;
        return;
    }
    const double sigma = gx * gx + gy * gy + gz * gz;
    const double s4 = 0.25 * sigma;
    const auto out = evaluate_xc(type, rho / 2.0, rho / 2.0, s4, s4, s4);
    vxc = out.vrho_alpha;
    exc = out.energy_density / rho;
    const double vsig_eff = out.vsigma_aa + 0.5 * out.vsigma_ab;
    fx = vsig_eff * gx;
    fy = vsig_eff * gy;
    fz = vsig_eff * gz;
}

/// Density × gradient sweep shared by the tests: sub-cutoff points, the
/// sigma = 0 (LDA-limit) column, and gradients from weak to dominating.
void make_closed_sweep(std::vector<double>& rho, std::vector<double>& gx,
                       std::vector<double>& gy, std::vector<double>& gz) {
    const double rho_vals[] = {0.0,  1e-14, 5e-13, 1e-12, 2e-10, 1e-8,
                               1e-4, 0.005, 0.05,  0.5,   2.0,   10.0};
    // |grad rho| magnitudes; components split anisotropically so all three
    // flux lanes are exercised with distinct values.
    const double g_vals[] = {0.0, 1e-10, 1e-6, 0.01, 0.3, 1.0, 8.0};
    for (const double r : rho_vals)
        for (const double g : g_vals) {
            rho.push_back(r);
            gx.push_back(0.6 * g);
            gy.push_back(-0.8 * g);
            gz.push_back(0.3 * g);
        }
}

/// Host reference of the PW spin path: positive-part densities, local
/// derivative masked at nonpositive raw spins, raw-gradient fluxes.
void host_ref_spin(XCType type, double ra, double rb, double gax, double gay,
                   double gaz, double gbx, double gby, double gbz, double& vxa,
                   double& vxb, double& exc, double& fax, double& fay,
                   double& faz, double& fbx, double& fby, double& fbz,
                   ATV::electronic::PbeEndpoint endpoint =
                       ATV::electronic::PbeEndpoint::Native) {
    const bool active_a = ra > 0.0;
    const bool active_b = rb > 0.0;
    if (ra < 0.0)
        ra = 0.0;
    if (rb < 0.0)
        rb = 0.0;
    const double rtot = ra + rb;
    const double cutoff = endpoint == ATV::electronic::PbeEndpoint::Native
                              ? ATV::electronic::internal::kXcVacuumDensity
                              : ATV::electronic::internal::kSpinDensityFloor;
    if (rtot < cutoff) {
        vxa = vxb = exc = 0.0;
        fax = fay = faz = fbx = fby = fbz = 0.0;
        return;
    }
    double saa = gax * gax + gay * gay + gaz * gaz;
    double sbb = gbx * gbx + gby * gby + gbz * gbz;
    double sab = gax * gbx + gay * gby + gaz * gbz;
    const auto out = evaluate_xc(type, ra, rb, saa, sab, sbb, false, endpoint);
    vxa = active_a ? out.vrho_alpha : 0.0;
    vxb = active_b ? out.vrho_beta : 0.0;
    exc = out.energy_density / rtot;
    const double caa = 2.0 * out.vsigma_aa;
    const double cbb = 2.0 * out.vsigma_bb;
    const double cab = out.vsigma_ab;
    fax = caa * gax + cab * gbx;
    fay = caa * gay + cab * gby;
    faz = caa * gaz + cab * gbz;
    fbx = cbb * gbx + cab * gax;
    fby = cbb * gby + cab * gay;
    fbz = cbb * gbz + cab * gaz;
}

/// Spin-density × gradient sweep: empty and sub-cutoff spins, polarized and
/// unpolarized valence densities.
void make_spin_sweep(std::vector<double>& ra, std::vector<double>& rb,
                     std::vector<double>& gax, std::vector<double>& gay,
                     std::vector<double>& gaz, std::vector<double>& gbx,
                     std::vector<double>& gby, std::vector<double>& gbz) {
    const double rho_a_vals[] = {0.0, 1e-14, 1e-8, 0.01, 0.2, 1.0, 3.0};
    const double rho_b_vals[] = {0.0, 1e-14, 5e-9, 0.005, 0.1, 0.8, 2.5};
    const double g_vals[] = {0.0, 0.01, 0.5, 2.0};
    for (const double a : rho_a_vals)
        for (const double b : rho_b_vals)
            for (const double g : g_vals) {
                ra.push_back(a);
                rb.push_back(b);
                // Anisotropic spin gradients so all flux lanes fire.
                gax.push_back(0.6 * g);
                gay.push_back(-0.4 * g);
                gaz.push_back(0.3 * g);
                gbx.push_back(-0.2 * g);
                gby.push_back(0.7 * g);
                gbz.push_back(-0.5 * g);
            }
}

void check_cuda(cudaError_t e, const char* what) {
    ASSERT_EQ(e, cudaSuccess) << what << ": " << cudaGetErrorString(e);
}

/// Device buffers on one stream, freed after draining it.
struct SpinTestBuffers {
    cudaStream_t stream;
    std::vector<void*> allocations;
    explicit SpinTestBuffers(cudaStream_t stream) : stream(stream) {}
    ~SpinTestBuffers() {
        cudaStreamSynchronize(stream);
        for (void* pointer : allocations)
            cudaFree(pointer);
    }
    template <class T>
    T* allocate(std::size_t count) {
        if (!count)
            return nullptr;
        T* pointer = nullptr;
        const auto status = cudaMalloc(&pointer, count * sizeof(T));
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        allocations.push_back(pointer);
        return pointer;
    }
    template <class T>
    T* upload(const std::vector<T>& values) {
        auto* pointer = allocate<T>(values.size());
        if (pointer)
            check_cuda(cudaMemcpyAsync(pointer, values.data(),
                                       values.size() * sizeof(T),
                                       cudaMemcpyHostToDevice, stream),
                       "spin input upload");
        return pointer;
    }
};

using RawSpinPoint = std::array<double, 8>;
using RawSpinValue = std::array<double, 9>; // va,vb,epsilon,flux_a[3],flux_b[3]

/// `xc_pbe_spin_grid` with the requested density policy on a list of points
/// (ρ_α, ρ_β, ∇ρ_α, ∇ρ_β).
std::vector<RawSpinValue>
run_spin_points(XCType xc, const std::vector<RawSpinPoint>& points,
                SpinDensityPolicy policy,
                ATV::electronic::PbeEndpoint endpoint =
                    ATV::electronic::PbeEndpoint::Native) {
    SpinTestBuffers buffers(nullptr);
    const auto n = points.size();
    std::array<std::vector<double>, 8> input;
    std::array<double*, 8> device{};
    for (int channel = 0; channel < 8; ++channel) {
        input[channel].resize(n);
        for (std::size_t i = 0; i < n; ++i)
            input[channel][i] = points[i][channel];
        device[channel] = buffers.upload(input[channel]);
    }
    auto* va = buffers.allocate<double>(n);
    auto* vb = buffers.allocate<double>(n);
    auto* epsilon = buffers.allocate<double>(n);
    ATV::cuda::xc::xc_pbe_spin_grid(xc, device[0], device[1], device[2],
                                    device[3], device[4], device[5], device[6],
                                    device[7], va, vb, epsilon, int(n), nullptr,
                                    policy, endpoint);
    std::array<const double*, 9> output = {va,        vb,        epsilon,
                                           device[2], device[3], device[4],
                                           device[5], device[6], device[7]};
    std::vector<RawSpinValue> result(n);
    for (int channel = 0; channel < 9; ++channel) {
        std::vector<double> values(n);
        check_cuda(cudaMemcpy(values.data(), output[channel],
                              n * sizeof(double), cudaMemcpyDeviceToHost),
                   "spin point download");
        for (std::size_t i = 0; i < n; ++i)
            result[i][channel] = values[i];
    }
    return result;
}

} // namespace

class XcPbe : public ::testing::TestWithParam<XCType> {};

INSTANTIATE_TEST_SUITE_P(PbeFamily, XcPbe,
                         ::testing::Values(XCType::PBE, XCType::PBEsol,
                                           XCType::RevPBE, XCType::RPBE,
                                           XCType::PW86PBE));

TEST_P(XcPbe, XcPbeGridMatchesCpuEvaluateXc) {
    std::vector<double> rho, gx, gy, gz;
    make_closed_sweep(rho, gx, gy, gz);
    const int nr = static_cast<int>(rho.size());

    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gx = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gy = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gz = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    ASSERT_EQ(cudaMemcpy(d_rho, rho.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gx, gx.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gy, gy.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gz, gz.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    xc_pbe_grid(GetParam(), d_rho, d_gx, d_gy, d_gz, d_vxc, d_exc, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> vxc(nr), exc(nr), fx(nr), fy(nr), fz(nr);
    ASSERT_EQ(cudaMemcpy(vxc.data(), d_vxc, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(exc.data(), d_exc, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    // The kernel overwrites the gradient arrays with the flux.
    ASSERT_EQ(cudaMemcpy(fx.data(), d_gx, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fy.data(), d_gy, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fz.data(), d_gz, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (int i = 0; i < nr; ++i) {
        double rv, re, rfx, rfy, rfz;
        host_ref_closed(GetParam(), rho[i], gx[i], gy[i], gz[i], rv, re, rfx,
                        rfy, rfz);
        // Same relative-aware bound as the LDA kernel test (1e-12·max(1,|·|)):
        // the residual is the libdevice/libm spread over the chained
        // pow/exp/log, ≲ 1 ulp each.
        const auto tol = [](double ref) {
            return 1e-12 * std::fmax(1.0, std::abs(ref));
        };
        EXPECT_NEAR(vxc[i], rv, tol(rv))
            << "vxc mismatch at rho=" << rho[i] << " |g|x=" << gx[i];
        EXPECT_NEAR(exc[i], re, tol(re))
            << "exc mismatch at rho=" << rho[i] << " |g|x=" << gx[i];
        EXPECT_NEAR(fx[i], rfx, tol(rfx))
            << "flux_x mismatch at rho=" << rho[i] << " |g|x=" << gx[i];
        EXPECT_NEAR(fy[i], rfy, tol(rfy))
            << "flux_y mismatch at rho=" << rho[i] << " |g|x=" << gx[i];
        EXPECT_NEAR(fz[i], rfz, tol(rfz))
            << "flux_z mismatch at rho=" << rho[i] << " |g|x=" << gx[i];
    }

    cudaFree(d_rho);
    cudaFree(d_gx);
    cudaFree(d_gy);
    cudaFree(d_gz);
    cudaFree(d_vxc);
    cudaFree(d_exc);
}

// At sigma = 0 the device kernel must be the PW92-based PBE limit — NOT the
// VWN5 LSDA that xc_lsda_grid implements. The two correlation bases disagree
// by ~1e-4 Ha at valence densities, so a kernel that silently reused the
// LSDA path would sail past a loose tolerance; this pins the base.
TEST_P(XcPbe, XcPbeGridUsesPw92BaseAtZeroGradient) {
    const std::vector<double> rho = {0.005, 0.05, 0.5, 2.0};
    const int nr = static_cast<int>(rho.size());
    std::vector<double> zeros(nr, 0.0);

    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gx = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gy = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gz = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    cudaMemcpy(d_rho, rho.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gx, zeros.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gy, zeros.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gz, zeros.data(), nr * sizeof(double), cudaMemcpyHostToDevice);

    xc_pbe_grid(GetParam(), d_rho, d_gx, d_gy, d_gz, d_vxc, d_exc, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> exc(nr);
    cudaMemcpy(exc.data(), d_exc, nr * sizeof(double), cudaMemcpyDeviceToHost);

    double max_pbe_gap = 0, max_vwn5_gap = 1e300;
    for (int i = 0; i < nr; ++i) {
        const double exc_pbe0 =
            evaluate_xc(GetParam(), rho[i] / 2.0, rho[i] / 2.0).energy_density
            / rho[i];
        const double exc_lsda =
            evaluate_xc(XCType::LSDA, rho[i] / 2.0, rho[i] / 2.0).energy_density
            / rho[i];
        max_pbe_gap = std::max(max_pbe_gap, std::abs(exc[i] - exc_pbe0));
        max_vwn5_gap = std::min(max_vwn5_gap, std::abs(exc[i] - exc_lsda));
    }
    EXPECT_LE(max_pbe_gap, 1e-12);
    EXPECT_GT(max_vwn5_gap, 1e-6) << "device eps_xc at sigma=0 is "
                                     "indistinguishable from VWN5 LSDA";

    cudaFree(d_rho);
    cudaFree(d_gx);
    cudaFree(d_gy);
    cudaFree(d_gz);
    cudaFree(d_vxc);
    cudaFree(d_exc);
}

// The sub-cutoff points must be exactly zero (cutoff branch), including the
// flux the kernel writes over the gradient arrays.
TEST_P(XcPbe, XcPbeGridReturnsExactZeroBelowCutoff) {
    std::vector<double> rho = {0.0, 1e-14, 5e-13, 9.99e-13};
    const int nr = static_cast<int>(rho.size());
    std::vector<double> g(nr, 0.7); // nonzero gradient: must still zero out

    auto* d_rho = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gx = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gy = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gz = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));
    cudaMemcpy(d_rho, rho.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gx, g.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gy, g.data(), nr * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gz, g.data(), nr * sizeof(double), cudaMemcpyHostToDevice);

    xc_pbe_grid(GetParam(), d_rho, d_gx, d_gy, d_gz, d_vxc, d_exc, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> vxc(nr), exc(nr), fx(nr);
    cudaMemcpy(vxc.data(), d_vxc, nr * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(exc.data(), d_exc, nr * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(fx.data(), d_gx, nr * sizeof(double), cudaMemcpyDeviceToHost);
    for (int i = 0; i < nr; ++i) {
        EXPECT_EQ(vxc[i], 0.0);
        EXPECT_EQ(exc[i], 0.0);
        EXPECT_EQ(fx[i], 0.0);
    }
    cudaFree(d_rho);
    cudaFree(d_gx);
    cudaFree(d_gy);
    cudaFree(d_gz);
    cudaFree(d_vxc);
    cudaFree(d_exc);
}

TEST(XcPbe, XcPbeGridRejectsUnsupportedFunctionalBeforeDeviceAccess) {
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::PBE0, XCType::BLYP,
          XCType::Custom, static_cast<XCType>(-1)}) {
        EXPECT_THROW(xc_pbe_grid(type, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0),
                     std::invalid_argument);
    }
}

TEST_P(XcPbe, XcPbeSpinGridMatchesCpuEvaluateXc) {
    std::vector<double> ra, rb, gax, gay, gaz, gbx, gby, gbz;
    make_spin_sweep(ra, rb, gax, gay, gaz, gbx, gby, gbz);
    const int nr = static_cast<int>(ra.size());

    auto* d_ra = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_rb = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gax = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gay = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gaz = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gbx = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gby = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_gbz = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxa = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_vxb = static_cast<double*>(dmalloc(nr * sizeof(double)));
    auto* d_exc = static_cast<double*>(dmalloc(nr * sizeof(double)));

    ASSERT_EQ(cudaMemcpy(d_ra, ra.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rb, rb.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gax, gax.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gay, gay.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gaz, gaz.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gbx, gbx.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gby, gby.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gbz, gbz.data(), nr * sizeof(double),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    xc_pbe_spin_grid(GetParam(), d_ra, d_rb, d_gax, d_gay, d_gaz, d_gbx, d_gby,
                     d_gbz, d_vxa, d_vxb, d_exc, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> vxa(nr), vxb(nr), exc(nr);
    std::vector<double> fax(nr), fay(nr), faz(nr), fbx(nr), fby(nr), fbz(nr);
    ASSERT_EQ(cudaMemcpy(vxa.data(), d_vxa, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(vxb.data(), d_vxb, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(exc.data(), d_exc, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fax.data(), d_gax, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fay.data(), d_gay, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(faz.data(), d_gaz, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fbx.data(), d_gbx, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fby.data(), d_gby, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(fbz.data(), d_gbz, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Closed-shell PBE uses 1e-12·max(1,|ref|). Full spin-PBE chains three
    // PW92 channels + φ(ζ) derivatives (~2–3× more pow/exp/log), so
    // libdevice vs libm spreads to a few 1e-12 on small v_ρ; 1e-11 absorbs it
    // without masking real algebra bugs (still ≪ energy dual-gate).
    const auto tol = [](double ref) {
        return 1e-11 * std::fmax(1.0, std::abs(ref));
    };
    for (int i = 0; i < nr; ++i) {
        double rvxa, rvxb, re, rfax, rfay, rfaz, rfbx, rfby, rfbz;
        host_ref_spin(GetParam(), ra[i], rb[i], gax[i], gay[i], gaz[i], gbx[i],
                      gby[i], gbz[i], rvxa, rvxb, re, rfax, rfay, rfaz, rfbx,
                      rfby, rfbz);
        EXPECT_NEAR(vxa[i], rvxa, tol(rvxa)) << "i=" << i << " vxa";
        EXPECT_NEAR(vxb[i], rvxb, tol(rvxb)) << "i=" << i << " vxb";
        EXPECT_NEAR(exc[i], re, tol(re)) << "i=" << i << " exc";
        EXPECT_NEAR(fax[i], rfax, tol(rfax)) << "i=" << i << " fax";
        EXPECT_NEAR(fay[i], rfay, tol(rfay)) << "i=" << i << " fay";
        EXPECT_NEAR(faz[i], rfaz, tol(rfaz)) << "i=" << i << " faz";
        EXPECT_NEAR(fbx[i], rfbx, tol(rfbx)) << "i=" << i << " fbx";
        EXPECT_NEAR(fby[i], rfby, tol(rfby)) << "i=" << i << " fby";
        EXPECT_NEAR(fbz[i], rfbz, tol(rfbz)) << "i=" << i << " fbz";
    }

    cudaFree(d_ra);
    cudaFree(d_rb);
    cudaFree(d_gax);
    cudaFree(d_gay);
    cudaFree(d_gaz);
    cudaFree(d_gbx);
    cudaFree(d_gby);
    cudaFree(d_gbz);
    cudaFree(d_vxa);
    cudaFree(d_vxb);
    cudaFree(d_exc);
}

// Differentiate the actual device energy, independently of CPU derivatives:
// d(rho*epsilon)/d rho_sigma = local v_sigma and
// d(rho*epsilon)/d grad_d rho_sigma = flux_sigma,d.
TEST_P(XcPbe, XcPbeSpinGridPotentialAndFluxMatchEnergyFiniteDifference) {
    constexpr int nc = 8;
    constexpr int nr = 1 + 2 * nc;
    constexpr double h = 1e-6;
    const std::array<double, nc> base = {.2, .07, .1, -.2, .08, -.04, .06, .03};
    std::array<std::array<double, nr>, nc> inputs{}, outputs{};
    std::array<double, nr> epsilon{};
    for (int c = 0; c < nc; ++c) {
        inputs[c].fill(base[c]);
        inputs[c][1 + 2 * c] += h;
        inputs[c][2 + 2 * c] -= h;
    }
    std::array<double*, nc> device{};
    std::array<double*, 2> potential{};
    double* d_epsilon = static_cast<double*>(dmalloc(nr * sizeof(double)));
    for (int c = 0; c < nc; ++c) {
        device[c] = static_cast<double*>(dmalloc(nr * sizeof(double)));
        ASSERT_EQ(cudaMemcpy(device[c], inputs[c].data(), nr * sizeof(double),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
    }
    for (auto& p : potential)
        p = static_cast<double*>(dmalloc(nr * sizeof(double)));
    xc_pbe_spin_grid(GetParam(), device[0], device[1], device[2], device[3],
                     device[4], device[5], device[6], device[7], potential[0],
                     potential[1], d_epsilon, nr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(epsilon.data(), d_epsilon, nr * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int c = 0; c < nc; ++c) {
        const auto* source = c < 2 ? potential[c] : device[c];
        ASSERT_EQ(cudaMemcpy(outputs[c].data(), source, nr * sizeof(double),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const int plus = 1 + 2 * c, minus = 2 + 2 * c;
        const double f_plus =
            (inputs[0][plus] + inputs[1][plus]) * epsilon[plus];
        const double f_minus =
            (inputs[0][minus] + inputs[1][minus]) * epsilon[minus];
        EXPECT_NEAR(outputs[c][0], (f_plus - f_minus) / (2 * h), 5e-9)
            << "density/gradient channel=" << c;
    }
    for (auto* p : device)
        cudaFree(p);
    for (auto* p : potential)
        cudaFree(p);
    cudaFree(d_epsilon);
}

// The GPW point contract (RawFunctional): raw spin densities, including
// signed and zero ones, against CPU evaluate_xc. This checks the existing
// point API contract, including its signed-density extension. It does NOT
// establish variationality of that unphysical extension or the regulated
// empty-spin endpoint.
TEST_P(XcPbe, XcPbeSpinGridDistinguishesLocalMasksFromRawFluxes) {
    const std::vector<RawSpinPoint> points = {
        {.2, .1, .2, -.1, .1, -.1, .05, .02},
        {.2, 0, .1, .1, 0, 0, 0, 0},
        {0, .2, 0, 0, 0, .1, .1, 0},
        {.2, -.01, .2, -.1, .1, -.1, .05, .02},
        {-.01, .2, -.1, .05, .02, .2, -.1, .1},
        {0, 0, 0, 0, 0, 0, 0, 0},
        {-1e-4, 0, .01, 0, 0, 0, 0, 0}};
    const auto projected =
        run_spin_points(GetParam(), points, SpinDensityPolicy::PositivePart);
    const auto actual =
        run_spin_points(GetParam(), points, SpinDensityPolicy::RawFunctional);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        RawSpinValue pw{};
        host_ref_spin(GetParam(), p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                      p[7], pw[0], pw[1], pw[2], pw[3], pw[4], pw[5], pw[6],
                      pw[7], pw[8]);
        for (int channel = 0; channel < 9; ++channel)
            EXPECT_NEAR(projected[i][channel], pw[channel],
                        std::min(1e-9 * std::abs(pw[channel]),
                                 1e-11 * std::max(1., std::abs(pw[channel]))))
                << "projected point=" << i << " channel=" << channel;
        double saa = 0, sab = 0, sbb = 0;
        for (int k = 0; k < 3; ++k) {
            saa += p[2 + k] * p[2 + k];
            sab += p[2 + k] * p[5 + k];
            sbb += p[5 + k] * p[5 + k];
        }
        const auto cpu =
            ATV::cpu::xc::evaluate_xc(GetParam(), p[0], p[1], saa, sab, sbb);
        RawSpinValue expected{};
        if (p[0] + p[1] >= 1e-12) {
            expected[0] = cpu.vrho_alpha;
            expected[1] = cpu.vrho_beta;
            expected[2] = cpu.energy_density / (p[0] + p[1]);
            for (int k = 0; k < 3; ++k) {
                expected[3 + k] =
                    2 * cpu.vsigma_aa * p[2 + k] + cpu.vsigma_ab * p[5 + k];
                expected[6 + k] =
                    2 * cpu.vsigma_bb * p[5 + k] + cpu.vsigma_ab * p[2 + k];
            }
        }
        for (int channel = 0; channel < 9; ++channel)
            EXPECT_NEAR(
                actual[i][channel], expected[channel],
                std::min(1e-9 * std::abs(expected[channel]),
                         1e-11 * std::max(1., std::abs(expected[channel]))))
                << "point=" << i << " channel=" << channel;
        EXPECT_NEAR((p[0] + p[1]) * actual[i][2], cpu.energy_density, 1e-11);
    }
}

TEST(XcPbe, XcPbeSpinGridRejectsUnsupportedFunctionalBeforeDeviceAccess) {
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::PBE0, XCType::BLYP,
          XCType::Custom, static_cast<XCType>(-1)}) {
        EXPECT_THROW(xc_pbe_spin_grid(type, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, 0),
                     std::invalid_argument);
    }
}

TEST(XcPbe, XcPbeSpinGridLibxc722MasksOnlyProjectedLocalPotential) {
    constexpr auto analytic = ATV::electronic::PbeEndpoint::Libxc722Analytic;
    std::vector<RawSpinPoint> points = {{.2, 0, .1, 0, 0, 0, 0, 0},
                                        {1e-13, 0},
                                        {.2, -.01, .1, 0, 0, 0, 0, 0},
                                        {.2, 0},
                                        {32 - 1.6e-13, 1.6e-13, .1, .1}};
    // Cross a block boundary and leave a partially filled final block.
    for (int i = 0; i < 513; ++i)
        points.push_back({.2 + i * .0001, .1, .1, -.2, .3, -.2, .04, .03});
    const auto pw = run_spin_points(XCType::PBE, points,
                                    SpinDensityPolicy::PositivePart, analytic);
    const auto raw = run_spin_points(
        XCType::PBE, points, SpinDensityPolicy::RawFunctional, analytic);
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        RawSpinValue v{};
        host_ref_spin(XCType::PBE, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                      p[7], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                      v[8], analytic);
        for (int k = 0; k < 9; ++k)
            EXPECT_NEAR(pw[i][k], v[k],
                        std::min(1e-9 * std::abs(v[k]),
                                 1e-12 * std::max(1., std::abs(v[k]))))
                << "point=" << i << " channel=" << k;
    }
    const auto ref = ATV::cpu::xc::evaluate_xc(XCType::PBE, .2, 0, .01, 0, 0,
                                               false, analytic);
    EXPECT_NEAR(raw[0][1], ref.vrho_beta, 1e-12 * std::abs(ref.vrho_beta));
    for (int i : {0, 2}) {
        EXPECT_EQ(pw[i][1], 0.);
        EXPECT_NEAR(pw[i][6], .1 * ref.vsigma_ab,
                    1e-12 * std::abs(.1 * ref.vsigma_ab));
    }
    EXPECT_LT(pw[1][2], 0.);
    EXPECT_NEAR(raw[3][1], -.24797588864295025, 1e-12);
    EXPECT_NEAR(raw[4][1], -.4607830824284478, 1e-12);
    EXPECT_THROW(run_spin_points(XCType::PBEsol, points,
                                 SpinDensityPolicy::PositivePart, analytic),
                 std::invalid_argument);
}
