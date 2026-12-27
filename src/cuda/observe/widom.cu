#include "atomiverse/cuda/observe/widom.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <math_constants.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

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

// A block owns a site. Divide it between the distinct wrapped bins,
// then stride over each contiguous range with the lanes assigned to it.
template <bool hard>
__global__ void insert(Grid grid, Coordinates r, const int2* ranges,
                       const double3* trials, double rc2, double sig6,
                       double epsilon, double shift, Weights* weights) {
    const auto [x, y, z] = grid;
    const double3 t = trials[blockIdx.x];
    const int nx = min(3, x.cells), ny = min(3, y.cells);
    const int count = nx * ny * min(3, z.cells);
    const int width = kDefaultBlock / count;
    const int bin = threadIdx.x / width;
    double du = 0;
    if (bin < count) {
        const int i = x.neighbor(x.bin(t.x), bin % nx);
        const int j = y.neighbor(y.bin(t.y), bin / nx % ny);
        const int k = z.neighbor(z.bin(t.z), bin / (nx * ny));
        const int2 range = ranges[grid.index(i, j, k)];
        for (int q = range.x + threadIdx.x % width; q < range.y; q += width) {
            const double dx = x.image(t.x - r.x[q]), dy = y.image(t.y - r.y[q]),
                         dz = z.image(t.z - r.z[q]);
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= rc2)
                continue;
            if (hard || d2 == 0) {
                du = CUDART_INF;
                break;
            }
            const double inv = 1.0 / d2, u = inv * inv * inv * sig6;
            du += 4 * epsilon * (u * u - u) - shift;
        }
    }
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage scratch;
    const double sum = Reduce(scratch).Sum(du);
    if (threadIdx.x == 0)
        weights[blockIdx.x] = isfinite(sum) ? Weights{sum, 1} : Weights{};
}
} // namespace

void Widom::sample(const cpu::Frame& frame) {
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
    // The public seed contract uses the same serial engine as cpu::Widom.
    auto rng = w.rng_;
    std::uniform_real_distribution<double> uniform;
    std::vector<double3> sites(w.n_trials);
    for (auto& t : sites)
        t = {uniform(rng) * grid.x.length, uniform(rng) * grid.y.length,
             uniform(rng) * grid.z.length};

    thrust::device_vector<double3> trials(sites.begin(), sites.end());
    thrust::device_vector<int2> ranges(
        grid.x.cells * grid.y.cells * grid.z.cells, int2{});
    thrust::device_vector<int> keys(n), rows(n);
    thrust::device_vector<StorageReal> data(6ULL * n);
    StorageReal* p = data.data().get();
    Coordinates sorted{};
    if (n) {
        const Coordinates src{p, p + n, p + 2ULL * n};
        sorted = {p + 3ULL * n, p + 4ULL * n, p + 5ULL * n};
        auto upload = [n](StorageReal* out, auto column) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(out, column.data(),
                                           n * sizeof(StorageReal),
                                           cudaMemcpyHostToDevice));
        };
        upload(src.x, frame.span(kAtom_x));
        upload(src.y, frame.span(kAtom_y));
        upload(src.z, frame.span(kAtom_z));
        assign_cells<<<grid_size(n), kDefaultBlock>>>(
            grid, src, n, keys.data().get(), rows.data().get());
        ATV_CUDA_CHECK(cudaGetLastError());
        thrust::sort_by_key(keys.begin(), keys.end(), rows.begin());
        gather<<<grid_size(n), kDefaultBlock>>>(
            src, sorted, n, keys.data().get(), rows.data().get(),
            ranges.data().get());
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    const double s = w.sigma;
    const Merge merge{w.temperature};
    thrust::device_vector<Weights> weights(w.n_trials);
    auto launch = [&]<bool hard>() {
        insert<hard><<<w.n_trials, kDefaultBlock>>>(
            grid, sorted, ranges.data().get(), trials.data().get(),
            w.cutoff * w.cutoff, s * s * s * s * s * s, w.epsilon, w.v_shift_,
            weights.data().get());
        ATV_CUDA_CHECK(cudaGetLastError());
    };
    if (w.potential == cpu::WidomPotential::hard_sphere)
        launch.operator()<true>();
    else
        launch.operator()<false>();
    const auto batch =
        thrust::reduce(weights.begin(), weights.end(), Weights{}, merge);
    const auto total = merge({w.min_du_, w.scaled_sum_}, batch);
    w.min_du_ = total.minimum;
    w.scaled_sum_ = total.sum;
    w.n_insertions_ += w.n_trials;
    w.rng_ = rng;
}
} // namespace ATV::cuda
