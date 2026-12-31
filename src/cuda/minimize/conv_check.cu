/// @file cuda/minimize/conv_check.cu
/// @brief Device reduction and publication of optimizer metrics.

#include "atomiverse/cuda/device/allocation.cuh"
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <cmath>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::minimizer
{

namespace
{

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
__global__ void conv_metrics(const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy,
                             const fixed_t* __restrict__ fz, const pos_t* __restrict__ x, const pos_t* __restrict__ y,
                             const pos_t* __restrict__ z, const pos_t* __restrict__ xc, const pos_t* __restrict__ yc,
                             const pos_t* __restrict__ zc, const mixed_t* __restrict__ x_prev, cuda::Box box,
                             acc_t* __restrict__ metrics, const int* __restrict__ fixed, int n, const int* enabled,
                             bool image_aligned)
{
    if (enabled && !*enabled)
        return;
    box = box.current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    auto f2 = static_cast<acc_t>(0);
    auto fmag = static_cast<acc_t>(0);
    auto d2 = static_cast<acc_t>(0);
    auto dmax = static_cast<acc_t>(0);
    if (i < n && (!fixed || !fixed[i]))
    {
        const auto fxi = decode_force<acc_t>(fx[i]);
        const auto fyi = decode_force<acc_t>(fy[i]);
        const auto fzi = decode_force<acc_t>(fz[i]);
        f2 = fxi * fxi + fyi * fyi + fzi * fzi;
        fmag = sqrt(f2);
        if (x_prev != nullptr)
        {
            mixed_t dx = load_position(x, xc, i) - x_prev[i];
            mixed_t dy = load_position(y, yc, i) - x_prev[n + i];
            mixed_t dz = load_position(z, zc, i) - x_prev[2 * n + i];
            if (!image_aligned)
                box.min_image(dx, dy, dz);
            const auto ax = static_cast<acc_t>(dx);
            const auto ay = static_cast<acc_t>(dy);
            const auto az = static_cast<acc_t>(dz);
            d2 = ax * ax + ay * ay + az * az;
            dmax = fmax(fabs(ax), fmax(fabs(ay), fabs(az)));
        }
    }

    ::cuda::std::array<acc_t, 2> sums = {f2, d2};

    using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, 2>, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    const auto out = Reduce(reduction).Reduce(sums, SumComponents<acc_t, 2>{});
    using Max = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ Max::TempStorage max_reduction;
    const acc_t fmag_max = Max(max_reduction).Reduce(fmag, ::cuda::maximum<>{});
    __syncthreads(); // CUB temporary storage is reused by the second maximum.
    const acc_t dmax_max = Max(max_reduction).Reduce(dmax, ::cuda::maximum<>{});
    if (threadIdx.x == 0)
    {
        ATV::cuda::atomic_max_nonneg(&metrics[0], fmag_max);
        atomicAdd(&metrics[1], out[0]);
        ATV::cuda::atomic_max_nonneg(&metrics[2], dmax_max);
        atomicAdd(&metrics[3], out[1]);
    }
}

__host__ __device__ void publish_metrics(ConvergenceMetrics& metrics, const ATV::minimizer::OptRecord& record,
                                         bool displacement)
{
    metrics.energy = record.energy;
    metrics.max_force = record.max_force;
    metrics.rms_force = record.rms_force;
    metrics.max_displacement = record.max_displacement;
    metrics.rms_displacement = record.rms_displacement;
    metrics.energy_change = record.energy_change;
    metrics.has_displacement = displacement;
}

// The launch boundary orders every block's contribution before the single
// writer. Keep the previous energy in the record itself. The first sample
// is independent of the optimizer step and of host trace retention.
__global__ void finish_metrics(const acc_t* sums, const double* energy, int mobile, BigInt step, bool first,
                               ATV::minimizer::OptRecord* record, internal::State* state, internal::TraceBlock* block,
                               bool displacement)
{
    if (state && !state->enabled)
        return;
    const double dof = 3.0 * (mobile > 0 ? mobile : 1);
    record->step = step;
    record->energy_change = first ? 1e30 : fabs(*energy - record->energy);
    record->energy = *energy;
    record->max_force = sums[0];
    record->rms_force = sqrt(sums[1] / dof);
    record->max_displacement = sums[2];
    record->rms_displacement = sqrt(sums[3] / dof);
    if (state)
    {
        if (block)
            block->records[block->size++] = *record;
        publish_metrics(state->metrics, *record, displacement);
    }
}

} // anonymous namespace

void ConvCheck::build(int n_atoms)
{
    n_ = n_atoms;
    try
    {
        ATV_CUDA_CHECK(device_malloc(&d_metrics_, 4 * sizeof(acc_t)));
        ATV_CUDA_CHECK(device_malloc(&d_record_, sizeof(*d_record_)));
        ATV_CUDA_CHECK(cudaMallocHost(&h_record_, sizeof(*h_record_)));
    }
    catch (...)
    {
        destroy();
        throw;
    }
    first_ = true;
    last_energy_ = 0;
    max_force_ = 0;
}

void ConvCheck::destroy()
{
    cudaFree(d_metrics_);
    cudaFree(d_record_);
    cudaFreeHost(h_record_);
    d_metrics_ = nullptr;
    d_record_ = nullptr;
    h_record_ = nullptr;
}

void ConvCheck::measure(const LaunchContext& ctx, const mixed_t* x_prev, BigInt step,
                        std::vector<ATV::minimizer::OptRecord>& trace)
{
    publish(ctx, x_prev, step);
    if (auto* batch = ctx.runtime.opt.batch)
    {
        if (!batch->trace)
            batch->trace = &trace;
    }
    else
    {
        trace.push_back(*h_record_);
    }
}

void ConvCheck::publish(const LaunchContext& ctx, const mixed_t* x_prev, BigInt step)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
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
    conv_metrics<<<grid, block, shmem, stream>>>(a.fx, a.fy, a.fz, a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr,
                                                 has_disp ? x_prev : nullptr, ctx.runtime.host_box, d_metrics_,
                                                 ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled, image_aligned_);
    const int mobile = ctx.runtime.opt.fixed ? ctx.runtime.opt.mobile : n;
    auto* batch = ctx.runtime.opt.batch;
    finish_metrics<<<1, 1, 0, stream>>>(d_metrics_, &frame.scalars->energy, mobile, step, first_, d_record_,
                                        batch ? batch->device : nullptr, batch ? batch->block : nullptr, has_disp);
    first_ = false;

    if (batch)
    {
        batch->check = this;
        return;
    }

    // Host Criterion::verdict still consumes this sample before the next move.
    ATV_CUDA_CHECK(cudaMemcpyAsync(h_record_, d_record_, sizeof(*d_record_), cudaMemcpyDeviceToHost, stream));
    if (EventRing* ring = ctx.runtime.profile)
        ring->count(Metric::bytes_d2h, sizeof(*d_record_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& rec = *h_record_;
    if (ConvergenceMetrics* m = ctx.runtime.loop.metrics)
        publish_metrics(*m, rec, has_disp);
    last_energy_ = rec.energy;
    max_force_ = rec.max_force;
}

} // namespace ATV::cuda::minimizer
