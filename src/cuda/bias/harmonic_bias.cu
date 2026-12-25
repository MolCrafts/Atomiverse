#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "../../core/bias/internal/rmsd_fit.h"
#include "../../cpu/bias/compact.h"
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

namespace internal {
struct Record {
    TagInt tags[4]{};
    int rows[4]{-1, -1, -1, -1};
    int count;
    double k, center;
    double cv = 0, energy = 0;
    enum { ok, invalid_tag, undefined_cv } error = ok;
};
} // namespace internal
namespace {
using internal::Record;

// One block owns the mapping. Only a cache miss walks the owned tag column.
// A second hit on the same slot marks the tuple ambiguous.
__device__ bool resolve(Record& rec, const std::int64_t* tags, int n) {
    const int lane = threadIdx.x;
    bool miss = false;
    if (lane < rec.count) {
        const int row = rec.rows[lane];
        miss = row < 0 || row >= n || tags[row] != rec.tags[lane];
    }
    if (!__syncthreads_or(miss))
        return true;
    __shared__ int found[4];
    if (lane < rec.count)
        found[lane] = -1;
    __syncthreads();
    bool duplicate = false;
    for (int row = lane; row < n; row += blockDim.x)
        for (int i = 0; i < rec.count; ++i)
            if (tags[row] == rec.tags[i] && atomicCAS(found + i, -1, row) != -1)
                duplicate = true;
    __syncthreads();
    if (__syncthreads_or(duplicate || (lane < rec.count && found[lane] < 0))) {
        if (lane == 0)
            rec.error = Record::invalid_tag;
        return false;
    }
    if (lane < rec.count)
        rec.rows[lane] = found[lane];
    __syncthreads();
    return true;
}

__global__ void setup(Record* out, Record initial, const std::int64_t* tags,
                      int n) {
    if (!threadIdx.x)
        *out = initial;
    __syncthreads();
    resolve(*out, tags, n);
}

template <int N>
__global__ void restrain(Record* state, Frame::Atoms a, int n, Box box_arg,
                         ForceFault* fault, bool forces, acc_t* energy,
                         acc_t* stress) {
    auto& rec = *state;
    if (rec.error != Record::ok || !resolve(rec, a.tag, n) || threadIdx.x)
        return;
    double r[N][3];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int row = rec.rows[i];
        r[i][0] = load_position(a.x, a.x_corr, row);
        r[i][1] = load_position(a.y, a.y_corr, row);
        r[i][2] = load_position(a.z, a.z_corr, row);
    }
    const auto box = box_arg.current().as<double>();
    ATV::bias::internal::Geometry g{};
    if (!ATV::bias::internal::evaluate(
            r,
            [&box](double& x, double& y, double& z) { box.min_image(x, y, z); },
            forces || stress, g)
        || !isfinite(g.value)) {
        rec.error = Record::undefined_cv;
        return;
    }
    const double d = g.value - rec.center, scale = -rec.k * d;
    rec.cv = g.value;
    rec.energy = 0.5 * rec.k * d * d;
    DeferredForceAdds<12> adds;
    if (forces) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto* grad = g.gradient[i];
            adds.add(3 * i, a.fx, rec.rows[i], scale * grad[0], fault);
            adds.add(3 * i + 1, a.fy, rec.rows[i], scale * grad[1], fault);
            adds.add(3 * i + 2, a.fz, rec.rows[i], scale * grad[2], fault);
        }
    }
    if (energy)
        atomicAdd(energy, acc_t(rec.energy));
    if (stress) {
        double v[6]{};
        g.virial(N, scale, v);
        for (int i = 0; i < 6; ++i)
            atomicAdd(stress + i, acc_t(v[i]));
    }
    adds.check(fault);
}
} // namespace

HarmonicBias::HarmonicBias(std::unique_ptr<cpu::bias::CollectiveVariable> cv,
                           double k, double center)
    : k_(k), center_(center) {
    if (!cv || !(k > 0))
        throw std::invalid_argument(
            "HarmonicBias: provide a CV and positive k");
    if (!cpu::bias::internal::BuiltinCV::visit(
            *cv, [this](const auto& tags, auto) {
                count_ = std::size(tags);
                std::copy_n(tags, count_, tags_);
            }))
        throw std::invalid_argument(
            "HarmonicBias: use DistanceCV, AngleCV or DihedralCV");
}

void HarmonicBias::build(const BuildContext& ctx) {
    if (cv_) {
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
        return;
    }
    Record initial{};
    std::copy_n(tags_, count_, initial.tags);
    initial.count = count_;
    initial.k = k_;
    initial.center = center_;
    ATV_CUDA_CHECK(device_malloc(&record_, sizeof(Record)));
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    setup<<<1, kDefaultBlock, 0, stream>>>(
        record_, initial, ctx.frame.atoms.tag, ctx.frame.n_local());
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    on_retrieve(ctx);
}

void HarmonicBias::invalidate_inputs(InputChange, const BuildContext& ctx) {
    if (cv_)
        return;
    // Keep failures sticky until the driver refreshes the input frame.
    ATV_CUDA_CHECK(
        cudaMemsetAsync(&record_->error, 0, sizeof(record_->error),
                        static_cast<cudaStream_t>(ctx.runtime.stream)));
}

void HarmonicBias::launch(const LaunchContext& ctx) {
    if (cv_) {
        const int n = static_cast<int>(cv_->rows_.size());
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        restrain<<<1, kDefaultBlock, 0, stream>>>(
            ctx.frame.atoms, rows_, n, data_ + 3, data_ + 3 + 3 * n, k_,
            center_, data_,
            ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr,
            ctx.forces_requested, ctx.frame.force_fault);
        ATV_CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto& f = ctx.frame;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto submit = [&]<int N>() {
        restrain<N><<<1, kDefaultBlock, 0, stream>>>(
            record_, f.atoms, f.n_local(), ctx.runtime.host_box, f.force_fault,
            ctx.forces_requested,
            ctx.energy_requested ? &f.scalars->energy : nullptr,
            ctx.stress_requested ? &f.scalars->stress[0] : nullptr);
    };
    if (count_ == 2)
        submit.operator()<2>();
    else if (count_ == 3)
        submit.operator()<3>();
    else
        submit.operator()<4>();
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBias::on_retrieve(const BuildContext&) {
    if (cv_) {
        double result[3];
        ATV_CUDA_CHECK(
            cudaMemcpy(result, data_, sizeof(result), cudaMemcpyDeviceToHost));
        if (result[2])
            throw std::runtime_error(
                "RmsdCV: nonfinite fit or unconverged rotation");
        last_cv_ = result[0];
        last_u_ = result[1];
        return;
    }
    Record host{};
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, record_, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.error == Record::invalid_tag)
        throw std::runtime_error(
            "HarmonicBias: provide each selected tag exactly once locally");
    if (host.error == Record::undefined_cv)
        throw std::runtime_error("HarmonicBias: undefined CV geometry");
    last_cv_ = host.cv;
    last_u_ = host.energy;
}

void HarmonicBias::destroy(const DestroyContext&) {
    if (cv_) {
        ATV_CUDA_CHECK(cudaFree(std::exchange(rows_, nullptr)));
        ATV_CUDA_CHECK(cudaFree(std::exchange(data_, nullptr)));
        return;
    }
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}
} // namespace ATV::cuda::bias
