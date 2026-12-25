#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>
#include <stdexcept>
#include <utility>

#include "../../core/bias/internal/rmsd_fit.h"
#include "../../cpu/bias/compact.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::bias {
namespace internal {
struct SelectedTag {
    std::int64_t tag;
    int index;
};
} // namespace internal
namespace {
using Point = ::cuda::std::array<double, 3>;
using Moments = ::cuda::std::array<double, 9>;

__device__ Point position(const Frame::Atoms& a, int i) {
    return {load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i),
            load_position(a.z, a.z_corr, i)};
}

// The two words following the row cache hold miss and duplicate flags.
// A single block can invalidate the entire cache before lookup starts.
__global__ void validate_rows(const std::int64_t* tags, int owned,
                              const std::int64_t* selected, int n, int* rows,
                              const double* result) {
    bool miss = false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int row = rows[i];
        miss |= row < 0 || row >= owned || tags[row] != selected[i];
    }
    const bool refresh = __syncthreads_or(miss) && !result[2];
    if (!threadIdx.x) {
        rows[n] = refresh;
        rows[n + 1] = 0;
    }
    if (refresh)
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            rows[i] = -1;
}

__global__ void lookup_rows(const std::int64_t* tags, int owned,
                            const internal::SelectedTag* sorted, int n,
                            int* rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (!rows[n] || row >= owned)
        return;
    const auto tag = tags[row];
    const auto it = thrust::lower_bound(
        thrust::seq, sorted, sorted + n, tag,
        [] __device__(const internal::SelectedTag& entry, std::int64_t key) {
            return entry.tag < key;
        });
    if (it != sorted + n && it->tag == tag
        && atomicCAS(rows + it->index, -1, row) != -1)
        atomicExch(rows + n + 1, 1);
}

__global__ void check_rows(const int* rows, int n, double* result) {
    if (!rows[n])
        return;
    bool invalid = rows[n + 1];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        invalid |= rows[i] < 0;
    if (__syncthreads_or(invalid) && !threadIdx.x)
        result[2] = 2;
}

// One cooperative block keeps the entire fit on chip. Striding permits
// selections larger than a block without a fixed atom-count limit.
__global__ void restrain(Frame::Atoms a, const int* rows, int n,
                         const double* reference, double* residual, double k,
                         double target, double* result, acc_t* energy,
                         bool forces, acc_t* stress, ForceFault* fault) {
    if (result[2])
        return;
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
            if (forces || stress)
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
    if (!valid || !(forces || stress))
        return;
    using Virial = ::cuda::std::array<double, 6>;
    Virial v{};
    for (int i = lane; i < n; i += kDefaultBlock) {
        const int row = rows[i];
        const double fx = factor * residual[i], fy = factor * residual[n + i],
                     fz = factor * residual[2 * n + i];
        if (forces) {
            add_force_owned(a.fx, row, fx, fault);
            add_force_owned(a.fy, row, fy, fault);
            add_force_owned(a.fz, row, fz, fault);
        }
        if (stress) {
            const auto p = position(a, row);
            const double x = p[0] - origin[0] - center[0],
                         y = p[1] - origin[1] - center[1],
                         z = p[2] - origin[2] - center[2];
            v[0] += x * fx;
            v[1] += y * fy;
            v[2] += z * fz;
            v[3] += x * fy;
            v[4] += x * fz;
            v[5] += y * fz;
        }
    }
    if (stress) {
        using Reduce = cub::BlockReduce<Virial, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage scratch;
        const auto net = Reduce(scratch).Reduce(v, SumComponents<double, 6>{});
        if (!lane)
            for (int j = 0; j < 6; ++j)
                atomicAdd(stress + j, acc_t(net[j]));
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
        if (ctx.frame.row_counts)
            throw std::invalid_argument("RmsdCV: use single-GPU ownership");
        const auto n = cv_->reference_.size();
        count_ = static_cast<int>(n);
        std::vector<std::int64_t> selected(n);
        std::vector<internal::SelectedTag> sorted;
        sorted.reserve(n);
        for (const auto& [tag, index] : cv_->selection_) {
            selected[index] = tag;
            sorted.push_back({tag, index});
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](auto a, auto b) { return a.tag < b.tag; });
        // Last RMSD, last energy, sticky failure flag, then reference and scratch.
        std::vector<double> upload(3 + 3 * n);
        for (std::size_t i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j)
                upload[3 + j * n + i] = cv_->reference_[i][j];
        ATV_CUDA_CHECK(device_malloc(&data_, (3 + 6 * n) * sizeof(double)));
        try {
            ATV_CUDA_CHECK(device_malloc(&rows_, (n + 2) * sizeof(int)));
            ATV_CUDA_CHECK(device_malloc(&selected_, n * sizeof(*selected_)));
            ATV_CUDA_CHECK(device_malloc(&sorted_, n * sizeof(*sorted_)));
            ATV_CUDA_CHECK(cudaMemcpy(data_, upload.data(),
                                      upload.size() * sizeof(double),
                                      cudaMemcpyHostToDevice));
            ATV_CUDA_CHECK(cudaMemcpy(selected_, selected.data(),
                                      n * sizeof(*selected_),
                                      cudaMemcpyHostToDevice));
            ATV_CUDA_CHECK(cudaMemcpy(sorted_, sorted.data(),
                                      n * sizeof(*sorted_),
                                      cudaMemcpyHostToDevice));
            const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
            ATV_CUDA_CHECK(cudaMemsetAsync(rows_, -1, n * sizeof(int), stream));
            resolve_rows(ctx);
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
            on_retrieve(ctx);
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

void HarmonicBias::resolve_rows(const BuildContext& ctx) {
    const auto& frame = ctx.frame;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    validate_rows<<<1, kDefaultBlock, 0, stream>>>(
        frame.atoms.tag, frame.n_local(), selected_, count_, rows_, data_);
    lookup_rows<<<grid_size(frame.n_local()), kDefaultBlock, 0, stream>>>(
        frame.atoms.tag, frame.n_local(), sorted_, count_, rows_);
    check_rows<<<1, kDefaultBlock, 0, stream>>>(rows_, count_, data_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBias::invalidate_inputs(InputChange, const BuildContext& ctx) {
    if (cv_) {
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        ATV_CUDA_CHECK(cudaMemsetAsync(data_ + 2, 0, sizeof(double), stream));
        // A duplicate outside cached rows can leave every cached tag intact.
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rows_, -1, count_ * sizeof(int), stream));
        return;
    }
    // Keep failures sticky until the driver refreshes the input frame.
    ATV_CUDA_CHECK(
        cudaMemsetAsync(&record_->error, 0, sizeof(record_->error),
                        static_cast<cudaStream_t>(ctx.runtime.stream)));
}

void HarmonicBias::launch(const LaunchContext& ctx) {
    if (cv_) {
        const int n = count_;
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        resolve_rows({ctx.runtime, ctx.frame});
        restrain<<<1, kDefaultBlock, 0, stream>>>(
            ctx.frame.atoms, rows_, n, data_ + 3, data_ + 3 + 3 * n, k_,
            center_, data_,
            ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr,
            ctx.forces_requested,
            ctx.stress_requested ? ctx.frame.scalars->stress : nullptr,
            ctx.frame.force_fault);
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
        if (result[2] == 2)
            throw std::runtime_error(
                "RmsdCV: provide each selected tag exactly once locally");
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
        ATV_CUDA_CHECK(cudaFree(std::exchange(selected_, nullptr)));
        ATV_CUDA_CHECK(cudaFree(std::exchange(sorted_, nullptr)));
        ATV_CUDA_CHECK(cudaFree(std::exchange(rows_, nullptr)));
        ATV_CUDA_CHECK(cudaFree(std::exchange(data_, nullptr)));
        return;
    }
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}
} // namespace ATV::cuda::bias
