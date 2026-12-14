/// @file cuda/minimize/conv_check.cu
/// @brief Fused convergence-metric reduction and device publish.

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/termination.cuh"
#include <cmath>

#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV {
namespace cuda {
namespace minimizer {

namespace {

/// @brief Fused per-atom force + displacement metric reduction.
///
/// One pass produces all four convergence metrics:
///   metrics[0] = max_i |F_i|            (atomic max, non-negative)
///   metrics[1] = Σ_i |F_i|²             (atomic add)
///   metrics[2] = max_i,c |x_c − x_prev| (atomic max, non-negative)
///   metrics[3] = Σ_i |x − x_prev|²      (atomic add)
///
/// Forces are decoded from fixed point and every metric reduces in acc_t.
/// Displacements use the reconstructed coordinate (primary + correction) in
/// mixed_t and are minimum-imaged through the by-value FP64 Box: the step
/// kernels wrap positions back into the cell (MD-integrator form), so a
/// raw `x − x_prev` across the boundary would report a spurious ~L jump
/// that the CPU components (which never wrap) cannot see.
///
/// `x_prev` may be null (step 0) — displacement metrics stay 0.
__global__ void
conv_metrics(const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy,
             const fixed_t* __restrict__ fz, const pos_t* __restrict__ x,
             const pos_t* __restrict__ y, const pos_t* __restrict__ z,
             const pos_t* __restrict__ xc, const pos_t* __restrict__ yc,
             const pos_t* __restrict__ zc, const mixed_t* __restrict__ x_prev,
             cuda::Box box, acc_t* __restrict__ metrics, int n) {
    box = box.current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    acc_t f2 = acc_t(0), fmag = acc_t(0);
    acc_t d2 = acc_t(0), dmax = acc_t(0);
    if (i < n) {
        const acc_t fxi = decode_force<acc_t>(fx[i]);
        const acc_t fyi = decode_force<acc_t>(fy[i]);
        const acc_t fzi = decode_force<acc_t>(fz[i]);
        f2 = fxi * fxi + fyi * fyi + fzi * fzi;
        fmag = sqrt(f2);
        if (x_prev != nullptr) {
            mixed_t dx = load_position(x, xc, i) - x_prev[i];
            mixed_t dy = load_position(y, yc, i) - x_prev[n + i];
            mixed_t dz = load_position(z, zc, i) - x_prev[2 * n + i];
            box.min_image(dx, dy, dz);
            const acc_t ax = acc_t(dx), ay = acc_t(dy), az = acc_t(dz);
            d2 = ax * ax + ay * ay + az * az;
            dmax = fmax(fabs(ax), fmax(fabs(ay), fabs(az)));
        }
    }

    ::cuda::std::array<acc_t, 2> sums = {f2, d2};

    using Reduce =
        cub::BlockReduce<::cuda::std::array<acc_t, 2>, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage reduction;
    const auto out = Reduce(reduction).Reduce(sums, SumComponents<acc_t, 2>{});
    using Max = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ typename Max::TempStorage max_reduction;
    const acc_t fmag_max = Max(max_reduction).Reduce(fmag, ::cuda::maximum<>{});
    __syncthreads(); // CUB temporary storage is reused by the second maximum.
    const acc_t dmax_max = Max(max_reduction).Reduce(dmax, ::cuda::maximum<>{});
    if (threadIdx.x == 0) {
        ATV::cuda::atomic_max_nonneg(&metrics[0], fmag_max);
        atomicAdd(&metrics[1], out[0]);
        ATV::cuda::atomic_max_nonneg(&metrics[2], dmax_max);
        atomicAdd(&metrics[3], out[1]);
    }
}

__global__ void conv_publish_k(const Termination::Record* record,
                               ConvergenceMetrics* m, const acc_t* sums,
                               const SystemScalars* scalars, int* has_sample,
                               int n, bool displacement) {
    if (!live(record))
        return;
    const double energy = scalars->energy;
    m->energy_change = *has_sample ? fabs(energy - m->energy) : 1e30;
    m->energy = energy;
    m->max_force = sums[0];
    m->rms_force = sqrt(sums[1] / (3.0 * n));
    m->max_displacement = sums[2];
    m->rms_displacement = sqrt(sums[3] / (3.0 * n));
    m->has_displacement = displacement;
    *has_sample = 1;
}
} // namespace

void ConvCheck::build(int n_atoms) {
    n_ = n_atoms;
    ATV_CUDA_CHECK(cudaMalloc(&d_metrics_, 4 * sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMalloc(&has_sample_, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(has_sample_, 0, sizeof(int)));
}
void ConvCheck::destroy() {
    cudaFree(d_metrics_);
    cudaFree(has_sample_);
    d_metrics_ = nullptr;
    has_sample_ = nullptr;
}
void ConvCheck::measure(const LaunchContext& ctx, const mixed_t* x_prev,
                        BigInt step) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    const int n = n_;
    int block = cuda::kDefaultBlock;
    int grid = cuda::grid_size(n);
    constexpr int shmem = 0;

    // A displacement is measurable only when the optimizer kept the pre-step geometry
    // (SteepestDescent does not) AND has actually taken a step. The component knows;
    // the handler is told, through `has_displacement`. It must never guess from the
    // iteration counter.
    const bool has_disp = (x_prev != nullptr) && (step > 0);

    ATV_CUDA_CHECK(cudaMemsetAsync(d_metrics_, 0, 4 * sizeof(acc_t), stream));
    const auto& a = frame.atoms;
    conv_metrics<<<grid, block, shmem, stream>>>(
        a.fx, a.fy, a.fz, a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr,
        has_disp ? x_prev : nullptr, ctx.runtime.host_box, d_metrics_, n);
    auto& loop = *ctx.runtime.loop.termination;
    conv_publish_k<<<1, 1, 0, stream>>>(loop.record(), loop.metrics(),
                                        d_metrics_, frame.scalars, has_sample_,
                                        n, has_disp);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace minimizer
} // namespace cuda
} // namespace ATV
