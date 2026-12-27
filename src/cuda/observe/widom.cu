#include "atomiverse/cuda/observe/widom.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <math_constants.h>
#include <thrust/device_vector.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"

namespace ATV::cuda {
namespace {
struct Axis {
    double length, inverse;
    int cells;

    __device__ int bin(double x) const {
        const double f = x * inverse;
        return min(cells - 1, int((f - floor(f)) * cells));
    }
    __device__ int neighbor(int i, int offset) const {
        const int j = i + offset - 1;
        return j < 0 ? cells - 1 : (j == cells ? 0 : j);
    }
    __device__ double image(double d) const {
        return d - length * nearbyint(d * inverse);
    }
};

struct Grid {
    Axis x, y, z;
    __device__ int index(int i, int j, int k) const {
        return (k * y.cells + j) * x.cells + i;
    }
};

struct Coordinates {
    StorageReal *x, *y, *z;
};

__global__ void assign_cells(Grid grid, Coordinates r, int n, int* keys,
                             int* rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    keys[i] =
        grid.index(grid.x.bin(r.x[i]), grid.y.bin(r.y[i]), grid.z.bin(r.z[i]));
    rows[i] = i;
}

__global__ void gather(Coordinates src, Coordinates dst, int n, const int* keys,
                       const int* rows, int2* ranges) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int j = rows[i], key = keys[i];
    dst.x[i] = src.x[j];
    dst.y[i] = src.y[j];
    dst.z[i] = src.z[j];
    if (i == 0 || keys[i - 1] != key)
        ranges[key].x = i;
    if (i + 1 == n || keys[i + 1] != key)
        ranges[key].y = i + 1;
}

struct Weights {
    double minimum, sum;
};

struct Merge {
    double temperature;
    __host__ __device__ Weights operator()(Weights a, Weights b) const {
        if (!a.sum)
            return b;
        if (!b.sum)
            return a;
        if (a.minimum == b.minimum)
            return {a.minimum, a.sum + b.sum};
        if (a.minimum < b.minimum)
            return {a.minimum,
                    a.sum + b.sum * exp((a.minimum - b.minimum) / temperature)};
        return {b.minimum,
                b.sum + a.sum * exp((b.minimum - a.minimum) / temperature)};
    }
};

// Split the distinct periodic bins across a warp in dense cells. In
// dilute snapshots one thread can visit the entire neighborhood cheaply.
template <bool hard, int lanes>
__global__ void insert(Grid grid, Coordinates r, const int2* ranges,
                       const double3* trials, int size, double rc2, double sig6,
                       double epsilon, double shift, Weights* weights,
                       int* successes) {
    const auto group = warp::subgroup();
    const int site = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
    const int lane = threadIdx.x % lanes;
    double du = 0;
    bool excluded = false;
    if (site < size) {
        const auto [x, y, z] = grid;
        const double3 t = trials[site];
        const int nx = min(3, x.cells), ny = min(3, y.cells);
        const int count = nx * ny * min(3, z.cells);
        const int width = max(1, lanes / count);
        for (int bin = lane / width; bin < count; bin += lanes) {
            const int i = x.neighbor(x.bin(t.x), bin % nx);
            const int j = y.neighbor(y.bin(t.y), bin / nx % ny);
            const int k = z.neighbor(z.bin(t.z), bin / (nx * ny));
            const int2 range = ranges[grid.index(i, j, k)];
            for (int q = range.x + lane % width; q < range.y; q += width) {
                const double dx = x.image(t.x - r.x[q]),
                             dy = y.image(t.y - r.y[q]),
                             dz = z.image(t.z - r.z[q]);
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= rc2)
                    continue;
                if (hard || d2 == 0) {
                    excluded = true;
                    break;
                }
                const double inv = 1.0 / d2, u = inv * inv * inv * sig6;
                du += 4 * epsilon * (u * u - u) - shift;
            }
            if (excluded)
                break;
        }
        if constexpr (lanes > 1) {
            excluded = warp::any(excluded);
            if constexpr (!hard)
                du =
                    warp::reduce(group, du, cooperative_groups::plus<double>());
        }
    }
    if constexpr (hard) {
        using Reduce = cub::BlockReduce<int, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage storage;
        int accepted =
            Reduce(storage).Sum(int(site < size && !lane && !excluded));
        if (threadIdx.x == 0)
            atomicAdd(successes, accepted);
    } else if (site < size && !lane) {
        weights[site] = !excluded && isfinite(du) ? Weights{du, 1} : Weights{};
    }
}

__global__ void accumulate(Weights* total, const Weights* batch, Merge merge) {
    *total = merge(*total, *batch);
}

constexpr int batch_size = 16384;
} // namespace

struct Widom::Workspace {
    thrust::device_vector<int> indices, successes;
    thrust::device_vector<int2> ranges;
    thrust::device_vector<StorageReal> data;
    thrust::device_vector<double3> trials;
    thrust::device_vector<Weights> weights;
    thrust::device_vector<unsigned char> scratch;
    cudaStream_t compute{}, upload{};
    cudaEvent_t ready[2]{}, consumed[2]{};
    double3* sites{};
    std::mt19937_64 rng;
    int remaining{};
    Grid grid{};

    void init(int capacity) {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            ATV_CUDA_CHECK(
                cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            ATV_CUDA_CHECK(
                cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
        }
        ATV_CUDA_CHECK(cudaMallocHost(&sites, capacity * sizeof(double3)));
        trials.resize(2 * capacity);
    }
    ~Workspace() {
        if (upload)
            cudaStreamSynchronize(upload);
        if (compute)
            cudaStreamSynchronize(compute);
        if (sites)
            cudaFreeHost(sites);
        for (int i = 0; i < 2; ++i) {
            if (ready[i])
                cudaEventDestroy(ready[i]);
            if (consumed[i])
                cudaEventDestroy(consumed[i]);
        }
        if (upload)
            cudaStreamDestroy(upload);
        if (compute)
            cudaStreamDestroy(compute);
    }

    // Only the upload stream writes the pinned staging area. Its previous
    // copy has completed when the callback starts, even on the final tail.
    static void fill(void* ptr) {
        auto& a = *static_cast<Workspace*>(ptr);
        std::uniform_real_distribution<double> uniform;
        const int count = std::min(batch_size, a.remaining);
        for (int i = 0; i < count; ++i)
            a.sites[i] = {uniform(a.rng) * a.grid.x.length,
                          uniform(a.rng) * a.grid.y.length,
                          uniform(a.rng) * a.grid.z.length};
        a.remaining -= count;
    }
};

Widom::Widom(double temperature, double epsilon, double sigma, double cutoff,
             int n_trials, std::uint64_t seed)
    : state_(temperature, epsilon, sigma, cutoff, n_trials, seed) {}
Widom::Widom(double temperature, double diameter, int n_trials,
             std::uint64_t seed, cpu::WidomPotential tag)
    : state_(temperature, diameter, n_trials, seed, tag) {}
Widom::~Widom() = default;

void Widom::sample(const cpu::Frame& frame) try {
    if (!frame.box.is_orthorhombic())
        throw std::invalid_argument("Widom requires an orthorhombic box");
    auto& w = state_;
    const int n = frame.nlocal();
    // Limit the range table to O(N) even for a dilute snapshot.
    const int limit = std::clamp(int(std::ceil(std::cbrt(double(n)))), 1, 1290);
    auto axis = [&](int d) {
        const double length = frame.box.length(d);
        if (!(length > 0))
            throw std::invalid_argument("Widom: box edges must be > 0");
        return Axis{
            length, 1 / length,
            std::max(1, int(std::min(double(limit), length / w.cutoff)))};
    };
    const Grid grid{axis(0), axis(1), axis(2)};
    const int capacity = std::min(batch_size, w.n_trials);
    if (!workspace_) {
        workspace_ = std::make_unique<Workspace>();
        workspace_->init(capacity);
    }
    auto& a = *workspace_;
    a.grid = grid;
    a.rng = w.rng_;
    a.remaining = w.n_trials;
    const auto stream = a.compute;
    const int cells = grid.x.cells * grid.y.cells * grid.z.cells;
    const bool hard = w.potential == cpu::WidomPotential::hard_sphere;
    const Merge merge{w.temperature};
    a.indices.resize(4ULL * n);
    a.data.resize(6ULL * n);
    a.ranges.resize(cells);
    a.successes.resize(1);
    a.weights.resize(capacity + 2);
    auto* weights = a.weights.data().get();
    auto* batch = weights + capacity;
    auto* total = batch + 1;
    auto* successes = a.successes.data().get();
    auto* ranges = a.ranges.data().get();
    auto* keys = a.indices.data().get();
    auto sort = [&](void* temp, size_t& bytes) {
        ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            temp, bytes, keys, keys + n, keys + 2ULL * n, keys + 3ULL * n, n, 0,
            32, stream));
    };
    auto reduce = [&](void* temp, size_t& bytes, int count) {
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
            temp, bytes, weights, batch, count, merge, Weights{}, stream));
    };
    size_t sort_bytes = 0, reduce_bytes = 0;
    if (n)
        sort(nullptr, sort_bytes);
    if (!hard)
        reduce(nullptr, reduce_bytes, capacity);
    a.scratch.resize(std::max(sort_bytes, reduce_bytes));
    auto* scratch = a.scratch.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(ranges, 0, cells * sizeof(int2), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(successes, 0, sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(total, 0, sizeof(Weights), stream));
    Coordinates sorted{};
    if (n) {
        auto* p = a.data.data().get();
        const Coordinates src{p, p + n, p + 2ULL * n};
        sorted = {p + 3ULL * n, p + 4ULL * n, p + 5ULL * n};
        auto upload = [&](StorageReal* out, auto column) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(out, column.data(),
                                           n * sizeof(StorageReal),
                                           cudaMemcpyHostToDevice, stream));
        };
        upload(src.x, frame.span(kAtom_x));
        upload(src.y, frame.span(kAtom_y));
        upload(src.z, frame.span(kAtom_z));
        assign_cells<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            grid, src, n, keys, keys + 2ULL * n);
        ATV_CUDA_CHECK(cudaGetLastError());
        sort(scratch, sort_bytes);
        gather<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            src, sorted, n, keys + n, keys + 3ULL * n, ranges);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    const double s = w.sigma;
    const int neighbors = std::min(3, grid.x.cells) * std::min(3, grid.y.cells)
                          * std::min(3, grid.z.cells);
    const bool dense = 1LL * n * neighbors >= 1LL * warp::kSubgroupSize * cells;
    int slot = 0;
    for (int left = w.n_trials; left > 0; left -= capacity) {
        const int count = std::min(capacity, left);
        auto* sites = a.trials.data().get() + slot * capacity;
        // Generate the first batch while the grid builds. Subsequent fills
        // overlap evaluation without reading any device result on the host.
        if (left == w.n_trials)
            Workspace::fill(&a);
        else
            ATV_CUDA_CHECK(cudaLaunchHostFunc(a.upload, Workspace::fill, &a));
        ATV_CUDA_CHECK(cudaStreamWaitEvent(a.upload, a.consumed[slot]));
        ATV_CUDA_CHECK(cudaMemcpyAsync(sites, a.sites, count * sizeof(double3),
                                       cudaMemcpyHostToDevice, a.upload));
        ATV_CUDA_CHECK(cudaEventRecord(a.ready[slot], a.upload));
        ATV_CUDA_CHECK(cudaStreamWaitEvent(stream, a.ready[slot]));
        auto launch = [&]<bool sphere, int lanes>() {
            insert<sphere, lanes>
                <<<grid_size(count * lanes), kDefaultBlock, 0, stream>>>(
                    grid, sorted, ranges, sites, count, w.cutoff * w.cutoff,
                    s * s * s * s * s * s, w.epsilon, w.v_shift_, weights,
                    successes);
            ATV_CUDA_CHECK(cudaGetLastError());
        };
        if (hard) {
            if (dense)
                launch.operator()<true, warp::kSubgroupSize>();
            else
                launch.operator()<true, 1>();
        } else {
            if (dense)
                launch.operator()<false, warp::kSubgroupSize>();
            else
                launch.operator()<false, 1>();
        }
        ATV_CUDA_CHECK(cudaEventRecord(a.consumed[slot], stream));
        if (!hard) {
            reduce(scratch, reduce_bytes, count);
            accumulate<<<1, 1, 0, stream>>>(total, batch, merge);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        slot ^= 1;
    }
    Weights result{};
    int accepted = 0;
    if (hard)
        ATV_CUDA_CHECK(cudaMemcpyAsync(&accepted, successes, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
    else
        ATV_CUDA_CHECK(cudaMemcpyAsync(&result, total, sizeof(Weights),
                                       cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (hard)
        result.sum = accepted;
    result = merge({w.min_du_, w.scaled_sum_}, result);
    w.min_du_ = result.minimum;
    w.scaled_sum_ = result.sum;
    w.n_insertions_ += w.n_trials;
    w.rng_ = a.rng;
} catch (...) {
    // Drain any queued fills before retrying with the uncommitted seed.
    workspace_.reset();
    throw;
}
} // namespace ATV::cuda
