#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <stdexcept>
#include <utility>

#include "../../core/bias/internal/rmsd_fit.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::bias {
namespace {
using Point = ::cuda::std::array<double, 3>;
using Moments = ::cuda::std::array<double, 9>;

__device__ Point position(const Frame::Atoms& a, int i) {
    return {load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i),
            load_position(a.z, a.z_corr, i)};
}

// One cooperative block keeps the entire fit on chip. Striding permits
// selections larger than a block without a fixed atom-count limit.
__global__ void restrain(Frame::Atoms a, const int* rows, int n,
                         const double* reference, double* residual, double k,
                         double target, double* result, acc_t* energy,
                         bool forces, ForceFault* fault) {
    using Centroid = cub::BlockReduce<Point, kDefaultBlock>;
    using Covariance = cub::BlockReduce<Moments, kDefaultBlock>;
    using Norm = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Centroid::TempStorage centers;
    __shared__ typename Covariance::TempStorage products;
    __shared__ typename Norm::TempStorage norms;
    __shared__ double center[3], rotation[3][3], factor;
    __shared__ bool valid;
    const int lane = threadIdx.x;
    const auto origin = position(a, rows[0]);
    Point offsets{};
    for (int i = lane; i < n; i += kDefaultBlock) {
        const auto p = position(a, rows[i]);
        for (int j = 0; j < 3; ++j)
            offsets[j] += p[j] - origin[j];
    }
    const auto total =
        Centroid(centers).Reduce(offsets, SumComponents<double, 3>{});
    if (!lane)
        for (int j = 0; j < 3; ++j)
            center[j] = total[j] / n;
    __syncthreads();

    Moments local{};
    for (int i = lane; i < n; i += kDefaultBlock) {
        const auto p = position(a, rows[i]);
        for (int j = 0; j < 3; ++j)
            for (int m = 0; m < 3; ++m)
                local[3 * j + m] +=
                    (p[j] - origin[j] - center[j]) * reference[m * n + i];
    }
    const auto moments =
        Covariance(products).Reduce(local, SumComponents<double, 9>{});
    if (!lane) {
        double c[3][3];
        for (int j = 0; j < 3; ++j)
            for (int m = 0; m < 3; ++m)
                c[j][m] = moments[3 * j + m];
        valid = ATV::bias::internal::rmsd_fit(c, rotation);
        if (!valid)
            result[2] = 1;
    }
    __syncthreads();
    if (!valid)
        return;

    double sum = 0;
    for (int i = lane; i < n; i += kDefaultBlock) {
        const auto p = position(a, rows[i]);
        for (int j = 0; j < 3; ++j) {
            const auto& q = rotation[j];
            const double d = p[j] - origin[j] - center[j]
                             - (q[0] * reference[i] + q[1] * reference[n + i]
                                + q[2] * reference[2 * n + i]);
            sum += d * d;
            if (forces)
                residual[j * n + i] = d;
        }
    }
    const double square = Norm(norms).Sum(sum) / n;
    if (!lane) {
        valid = isfinite(square);
        if (!valid)
            result[2] = 1;
        else {
            const double r = ATV::bias::internal::rmsd_from_mean_square(square);
            const double delta = r - target;
            result[0] = r;
            result[1] = 0.5 * k * delta * delta;
            if (energy)
                *energy += result[1];
            factor = r == 0 ? 0 : -k * delta / (n * r);
        }
    }
    __syncthreads();
    if (valid && forces)
        for (int i = lane; i < n; i += kDefaultBlock) {
            const int row = rows[i];
            add_force_owned(a.fx, row, factor * residual[i], fault);
            add_force_owned(a.fy, row, factor * residual[n + i], fault);
            add_force_owned(a.fz, row, factor * residual[2 * n + i], fault);
        }
}
} // namespace

HarmonicBias::HarmonicBias(std::unique_ptr<cpu::bias::RmsdCV> cv, double k,
                           double center)
    : cv_(std::move(cv)), k_(k), center_(center) {
    if (!cv_)
        throw std::invalid_argument("HarmonicBias: null CV");
    if (!(k > 0))
        throw std::invalid_argument("HarmonicBias: k must be > 0");
}

void HarmonicBias::build(const BuildContext& ctx) {
    // Evaluate materializes a new Frame and rebuilds components on every
    // run. The single evaluation pass preserves the uploaded row order.
    std::vector<std::int64_t> tags(ctx.frame.n_local());
    ATV_CUDA_CHECK(cudaMemcpy(tags.data(), ctx.frame.atoms.tag,
                              tags.size() * sizeof(tags[0]),
                              cudaMemcpyDeviceToHost));
    const auto n = cv_->reference_.size();
    cv_->rows_.resize(n);
    cv_->resolve_tags(std::vector<TagInt>(tags.begin(), tags.end()));
    // Last RMSD, last energy, sticky failure flag, then reference and scratch.
    std::vector<double> upload(3 + 3 * n);
    for (std::size_t i = 0; i < n; ++i)
        for (int j = 0; j < 3; ++j)
            upload[3 + j * n + i] = cv_->reference_[i][j];
    ATV_CUDA_CHECK(device_malloc(&data_, (3 + 6 * n) * sizeof(double)));
    try {
        ATV_CUDA_CHECK(device_malloc(&rows_, n * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemcpy(data_, upload.data(),
                                  upload.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(rows_, cv_->rows_.data(), n * sizeof(int),
                                  cudaMemcpyHostToDevice));
    } catch (...) {
        destroy({ctx.runtime, ctx.frame});
        throw;
    }
}

void HarmonicBias::launch(const LaunchContext& ctx) {
    const int n = static_cast<int>(cv_->rows_.size());
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    restrain<<<1, kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, rows_, n, data_ + 3, data_ + 3 + 3 * n, k_, center_,
        data_, ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr,
        ctx.forces_requested, ctx.frame.force_fault);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBias::on_retrieve(const BuildContext&) {
    double result[3];
    ATV_CUDA_CHECK(
        cudaMemcpy(result, data_, sizeof(result), cudaMemcpyDeviceToHost));
    if (result[2])
        throw std::runtime_error(
            "RmsdCV: nonfinite fit or unconverged rotation");
    last_cv_ = result[0];
    last_u_ = result[1];
}

void HarmonicBias::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(std::exchange(rows_, nullptr)));
    ATV_CUDA_CHECK(cudaFree(std::exchange(data_, nullptr)));
}
} // namespace ATV::cuda::bias
