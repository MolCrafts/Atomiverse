/// @file cuda/xc/xc_lsda.cu
/// @brief Device port of the LSDA XC path used by
///        `cpu::pw::internal::XCBuilder::step(ws, XCType::LSDA)` — Slater
///        exchange + VWN5 or original PZ81 correlation.
///
/// NUMERICAL PARITY CONTRACT (device vs CPU, per grid point):
///   * `pow` / `log` / `atan2` / `sqrt` come from libdevice here and from
///     libm on the host. Both are accurate to ~1 ulp but are NOT bit-identical
///     implementations, so agreement is ~1e-15 relative per point, never
///     exact. The registered unit test asserts 1e-12·max(1,|ref|).
///   * The E_xc reduction is a fixed-geometry tree here and a serial loop on
///     the host: reproducible run-to-run on each side, ~1e-16 relative apart
///     from each other, and (being a tree) slightly MORE accurate than the
///     host's serial accumulation.
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/xc/xc_lsda.cuh"
#include "atomiverse/electronic/pz81.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <stdexcept>

namespace ATV {
namespace cuda {
namespace xc {

namespace {

using electronic::internal::ProjectedSpinDensity;

constexpr int kBlock = ::ATV::cuda::kDefaultBlock; // 256
/// Fixed stage-1 grid: the summation partition (and hence the reduction
/// tree) must not depend on `nr`, or E_xc stops being reproducible.
constexpr int kReduceBlocks = kXcEnergyPartials;
static_assert(kReduceBlocks == kBlock,
              "stage 2 reduces kReduceBlocks partials with kBlock threads");

// ── Constants (shared with xc_functional.cpp) ─────────────────────────────
__device__ constexpr double kPi = 3.14159265358979323846;
constexpr double kRhoMin = electronic::internal::kXcVacuumDensity;
constexpr double kSpinDensMin = electronic::internal::kSpinDensityFloor;
// Slater exchange constant C_x = (3/4)(3/π)^{1/3}.
constexpr double kCx = electronic::internal::kSlaterExchange;

/// At ζ = 0 the CPU evaluates f(0) = 0, f'(0) = 0 and ζ⁴ = 0 **exactly** in
/// IEEE arithmetic, so `ac·f/f''(0)·(1−ζ⁴)`, `(ecF−ecP)·f·ζ⁴` and ∂ε_c/∂ζ are
/// all exactly zero: the ferromagnetic and spin-stiffness channels cancel out
/// of both ε_c and v_c and only the paramagnetic Padé set survives.
__device__ __forceinline__ void
vwn5_correlation_zeta0(double rho_a, double rho_b, double& ec, double& vc_a) {
    // Per-spin density floor matching libxc work_lda clamping (CPU parity).
    rho_a = fmax(rho_a, kSpinDensMin);
    rho_b = fmax(rho_b, kSpinDensMin);

    const double rho = rho_a + rho_b;
    const double rs = pow(3.0 / (4.0 * kPi * rho), 1.0 / 3.0);
    const double x = sqrt(rs);

    constexpr auto para = electronic::internal::kVwnPara;
    ec = para.energy(x);
    // (r_s/3)·∂ε_c/∂r_s = (x/6)·∂ε_c/∂x because x = √r_s.
    vc_a = ec - x / 6.0 * para.radial(x);
}

/// One grid point: V_xc and ε_xc from the total density (restricted, ζ = 0).
__global__ void xc_lsda_kernel(const double* __restrict__ rho_r,
                               double* __restrict__ vxc_r,
                               double* __restrict__ exc_r, int nr, bool pz81) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;
    const double rho = rho_r[i];
    if (rho < kRhoMin) {
        vxc_r[i] = 0.0;
        exc_r[i] = 0.0;
        return;
    }
    const double ra = rho * 0.5;
    const double rb = rho * 0.5;

    if (pz81) {
        const auto point = electronic::internal::pz81_point(ra, rb);
        exc_r[i] = point.energy_density / rho;
        vxc_r[i] = point.vrho_alpha;
        return;
    }

    // Slater exchange — the per-spin form `slater_exchange` builds. The CPU
    // passes the UNFLOORED rho/2 here; only correlation floors its inputs.
    const double Cx_spin = pow(2.0, 1.0 / 3.0) * kCx;
    const double ex_a = -Cx_spin * pow(ra, 4.0 / 3.0);
    const double ex_b = -Cx_spin * pow(rb, 4.0 / 3.0);
    const double ex = (ex_a + ex_b) / rho;
    const double vx_a = -(4.0 / 3.0) * Cx_spin * pow(ra, 1.0 / 3.0);

    // VWN5 correlation (ζ = 0 branch).
    double ec, vc_a;
    vwn5_correlation_zeta0(ra, rb, ec, vc_a);

    exc_r[i] = ex + ec;
    vxc_r[i] = vx_a + vc_a;
}

__global__ void xc_lsda_spin_kernel(const double* __restrict__ rho_a,
                                    const double* __restrict__ rho_b,
                                    double* __restrict__ vxc_a,
                                    double* __restrict__ vxc_b,
                                    double* __restrict__ exc_r, int nr,
                                    bool pz81) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;
    const double ra_raw = rho_a[i];
    const double rb_raw = rho_b[i];
    const ProjectedSpinDensity density(ra_raw, rb_raw);
    if (density.vacuum()) {
        vxc_a[i] = 0.0;
        vxc_b[i] = 0.0;
        exc_r[i] = 0.0;
        return;
    }

    const auto point =
        pz81 ? electronic::internal::pz81_point(ra_raw, rb_raw)
             : electronic::internal::signed_lsda_point(ra_raw, rb_raw);
    exc_r[i] = point.energy_density / density.total();
    vxc_a[i] = point.vrho_alpha;
    vxc_b[i] = point.vrho_beta;
}

using EnergyReduce = cub::BlockReduce<double, kBlock>;

/// Stage 1: fixed grid of `kReduceBlocks` blocks, grid-stride over nr, one
/// partial per block. Threads past `nr` contribute the additive identity 0.
__global__ void xc_energy_stage1(const double* __restrict__ rho_r,
                                 const double* __restrict__ exc_r, int nr,
                                 double* __restrict__ partials) {
    __shared__ EnergyReduce::TempStorage storage;
    double acc = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nr;
         i += gridDim.x * blockDim.x)
        acc += rho_r[i] * exc_r[i];

    const double sum = EnergyReduce(storage).Sum(acc);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

/// Stage 1 collinear: Σ (ρ_α + ρ_β) ε_xc  (floors negatives like step_spin).
__global__ void xc_energy_spin_stage1(const double* __restrict__ rho_a,
                                      const double* __restrict__ rho_b,
                                      const double* __restrict__ exc_r, int nr,
                                      double* __restrict__ partials) {
    __shared__ EnergyReduce::TempStorage storage;
    double acc = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nr;
         i += gridDim.x * blockDim.x) {
        acc += ProjectedSpinDensity(rho_a[i], rho_b[i]).total() * exc_r[i];
    }
    const double sum = EnergyReduce(storage).Sum(acc);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

/// Stage 1: Σ (ρ_α V_xc^α + ρ_β V_xc^β) for e_xc_int_spin.
__global__ void xc_int_spin_stage1(const double* __restrict__ rho_a,
                                   const double* __restrict__ rho_b,
                                   const double* __restrict__ vxc_a,
                                   const double* __restrict__ vxc_b, int nr,
                                   double* __restrict__ partials) {
    __shared__ EnergyReduce::TempStorage storage;
    double acc = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nr;
         i += gridDim.x * blockDim.x) {
        // Raw density, including negative ringing. The potential already
        // carries the LSDA extension or the GGA divergence.
        const double ra = rho_a[i];
        const double rb = rho_b[i];
        acc += ra * vxc_a[i] + rb * vxc_b[i];
    }
    const double sum = EnergyReduce(storage).Sum(acc);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

/// Stage 2: one block reduces exactly `kReduceBlocks` partials, applies dV.
__global__ void xc_energy_stage2(const double* __restrict__ partials, double dV,
                                 double* __restrict__ out) {
    __shared__ EnergyReduce::TempStorage storage;
    const double sum = EnergyReduce(storage).Sum(partials[threadIdx.x]);
    if (threadIdx.x == 0)
        *out = sum * dV;
}

} // namespace

void xc_lsda_grid(cpu::xc::XCType type, const double* d_rho_r, double* d_vxc_r,
                  double* d_exc_r, int nr, cudaStream_t stream) {
    if (type != cpu::xc::XCType::LSDA && type != cpu::xc::XCType::PZ81)
        throw std::invalid_argument("Local grid requires LSDA or PZ81");
    if (nr <= 0)
        return;
    xc_lsda_kernel<<<::ATV::cuda::grid_size(nr, kBlock), kBlock, 0, stream>>>(
        d_rho_r, d_vxc_r, d_exc_r, nr, type == cpu::xc::XCType::PZ81);
}

void xc_lsda_spin_grid(cpu::xc::XCType type, const double* d_rho_a,
                       const double* d_rho_b, double* d_vxc_a, double* d_vxc_b,
                       double* d_exc_r, int nr, cudaStream_t stream) {
    if (type != cpu::xc::XCType::LSDA && type != cpu::xc::XCType::PZ81)
        throw std::invalid_argument("Local grid requires LSDA or PZ81");
    if (nr <= 0)
        return;
    xc_lsda_spin_kernel<<<::ATV::cuda::grid_size(nr, kBlock), kBlock, 0,
                          stream>>>(d_rho_a, d_rho_b, d_vxc_a, d_vxc_b, d_exc_r,
                                    nr, type == cpu::xc::XCType::PZ81);
}

void xc_energy(const double* d_rho_r, const double* d_exc_r, int nr, double dV,
               double* d_Exc, double* d_scratch, cudaStream_t stream) {
    cudaMemsetAsync(d_Exc, 0, sizeof(double), stream);
    if (nr <= 0)
        return;
    xc_energy_stage1<<<kReduceBlocks, kBlock, 0, stream>>>(d_rho_r, d_exc_r, nr,
                                                           d_scratch);
    xc_energy_stage2<<<1, kReduceBlocks, 0, stream>>>(d_scratch, dV, d_Exc);
}

void xc_energy_spin(const double* d_rho_a, const double* d_rho_b,
                    const double* d_exc_r, int nr, double dV, double* d_Exc,
                    double* d_scratch, cudaStream_t stream) {
    cudaMemsetAsync(d_Exc, 0, sizeof(double), stream);
    if (nr <= 0)
        return;
    xc_energy_spin_stage1<<<kReduceBlocks, kBlock, 0, stream>>>(
        d_rho_a, d_rho_b, d_exc_r, nr, d_scratch);
    xc_energy_stage2<<<1, kReduceBlocks, 0, stream>>>(d_scratch, dV, d_Exc);
}

void xc_int_spin(const double* d_rho_a, const double* d_rho_b,
                 const double* d_vxc_a, const double* d_vxc_b, int nr,
                 double dV, double* d_e_xc_int, double* d_scratch,
                 cudaStream_t stream) {
    cudaMemsetAsync(d_e_xc_int, 0, sizeof(double), stream);
    if (nr <= 0)
        return;
    xc_int_spin_stage1<<<kReduceBlocks, kBlock, 0, stream>>>(
        d_rho_a, d_rho_b, d_vxc_a, d_vxc_b, nr, d_scratch);
    xc_energy_stage2<<<1, kReduceBlocks, 0, stream>>>(d_scratch, dV,
                                                      d_e_xc_int);
}

} // namespace xc
} // namespace cuda
} // namespace ATV
