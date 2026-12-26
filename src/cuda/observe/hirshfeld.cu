#include "atomiverse/cpu/observe/internal/hirshfeld.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/observe/hirshfeld.cuh"

#include <algorithm>
#include <cmath>
#include <memory>

namespace ATV::cuda {
namespace {
using cpu::internal::HirshfeldGrid;
using Atom = HirshfeldGrid::Atom;
constexpr int threads = 128;
constexpr int batch_size = 65536;

struct Point {
    double x, y, z;

    __device__ double log_density(const Atom& a) const {
        const double dx = x - a.x, dy = y - a.y, dz = z - a.z;
        return (a.log_norm - a.beta * (dx * dx + dy * dy)) - a.beta * (dz * dz);
    }
};

constexpr int atom_tile = 32;
struct Partition {
    double peak, sum;
};

struct Combine {
    __device__ Partition operator()(Partition a, Partition b) const {
        if (a.sum == 0)
            return b;
        if (b.sum == 0)
            return a;
        if (a.peak < b.peak)
            return {b.peak, b.sum + a.sum * exp(a.peak - b.peak)};
        return {a.peak, a.sum + b.sum * exp(b.peak - a.peak)};
    }
};

// Both passes read consecutive samples across a warp. Keep each field
// contiguous so atom tiles can reuse the same prepared coordinates.
struct PointTile {
    double x[threads], y[threads], z[threads], peak[threads], scale[threads];

    __device__ Point point(int i) const { return {x[i], y[i], z[i]}; }
};

__global__ void prepare_points(HirshfeldGrid::Geometry grid, const double* rho,
                               std::size_t offset, int count, PointTile* points,
                               unsigned* invalid) {
    const int lane = threadIdx.x;
    const int i = blockIdx.x * threads + lane;
    if (i >= count)
        return;
    auto& tile = points[blockIdx.x];
    const auto index = offset + i;
    const auto row = index / grid.nz;
    tile.x[lane] = grid.origin[0] + (row / grid.ny) * grid.step[0];
    tile.y[lane] = grid.origin[1] + (row % grid.ny) * grid.step[1];
    tile.z[lane] = grid.origin[2] + (index % grid.nz) * grid.step[2];
    double density = rho[index];
    if (!isfinite(density) || density < 0) {
        atomicOr(invalid, 1u);
        density = 0;
    }
    tile.scale[lane] = density * grid.volume;
}

__global__ void normalize(const Atom* atoms, int n, int count,
                          PointTile* points, Partition* parts) {
    __shared__ Atom tile[atom_tile];
    const int base = blockIdx.x * atom_tile;
    const int width = min(atom_tile, n - base);
    if (threadIdx.x < width)
        tile[threadIdx.x] = atoms[base + threadIdx.x];
    __syncthreads();
    const int i = blockIdx.y * threads + threadIdx.x;
    if (i >= count)
        return;
    auto& samples = points[blockIdx.y];
    const auto p = samples.point(threadIdx.x);
    Partition part{};
    if (samples.scale[threadIdx.x] != 0) {
        for (int j = 0; j < width; ++j) {
            const double w = p.log_density(tile[j]);
            part = Combine{}(part, {w, 1});
        }
    }
    if (gridDim.x > 1) {
        parts[std::size_t(i) * gridDim.x + blockIdx.x] = part;
    } else if (part.sum > 0) {
        samples.peak[threadIdx.x] = part.peak;
        samples.scale[threadIdx.x] /= part.sum;
    }
}

__global__ void merge_tiles(PointTile* points, const Partition* parts,
                            int tiles) {
    using Merge = cub::BlockReduce<Partition, 32>;
    __shared__ Merge::TempStorage storage;
    const auto i = blockIdx.x;
    Partition local{};
    for (int t = threadIdx.x; t < tiles; t += blockDim.x)
        local = Combine{}(local, parts[std::size_t(i) * tiles + t]);
    const Partition total = Merge(storage).Reduce(local, Combine{});
    if (threadIdx.x == 0 && total.sum > 0) {
        points[i / threads].peak[i % threads] = total.peak;
        points[i / threads].scale[i % threads] /= total.sum;
    }
}

using Reduce = cub::BlockReduce<double, threads>;
__global__ void populations(const Atom* atoms, const PointTile* points,
                            int count, double* partial) {
    __shared__ Reduce::TempStorage storage;
    const int i = blockIdx.y * threads + threadIdx.x;
    double value = 0;
    if (i < count) {
        const auto& samples = points[blockIdx.y];
        const double scale = samples.scale[threadIdx.x];
        if (scale != 0) {
            const auto p = samples.point(threadIdx.x);
            value = exp(p.log_density(atoms[blockIdx.x])
                        - samples.peak[threadIdx.x])
                    * scale;
        }
    }
    const double sum = Reduce(storage).Sum(value);
    if (threadIdx.x == 0)
        partial[std::size_t(blockIdx.x) * gridDim.y + blockIdx.y] = sum;
}

__global__ void accumulate(const Atom* atoms, const double* partial, int tiles,
                           double* totals, bool last, double scale) {
    __shared__ Reduce::TempStorage storage;
    const auto a = blockIdx.x;
    double value = 0;
    for (int j = threadIdx.x; j < tiles; j += threads)
        value += partial[std::size_t(a) * tiles + j];
    const double sum = Reduce(storage).Sum(value);
    if (threadIdx.x == 0) {
        const double population = totals[a] + sum;
        totals[a] =
            last ? (atoms[a].nuclear_charge - population) * scale : population;
    }
}

template <class T>
auto buffer(std::size_t count) {
    T* ptr = nullptr;
    if (count)
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&cudaFree)>(ptr, cudaFree);
}
} // namespace

std::vector<double> hirshfeld_charge(const cpu::Frame& frame,
                                     const cpu::DensityGrid& g,
                                     std::span<const double> beta) {
    const HirshfeldGrid host(frame, g, beta);
    const auto n = host.atoms.size();
    const auto size = g.rho.size();
    const auto capacity = std::min<std::size_t>(size, batch_size);
    const int tiles_per_point = (n + atom_tile - 1) / atom_tile;
    auto parts =
        buffer<Partition>(tiles_per_point > 1 ? capacity * tiles_per_point : 0);
    auto atoms = buffer<Atom>(n);
    auto density = buffer<double>(size);
    const auto point_tiles = (capacity + threads - 1) / threads;
    auto points = buffer<PointTile>(point_tiles);
    auto partial = buffer<double>(n * point_tiles);
    auto totals = buffer<double>(n);
    auto invalid = buffer<unsigned>(1);
    double* result = nullptr;
    ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&result),
                                  n * sizeof(double) + sizeof(unsigned)));
    std::unique_ptr<double, decltype(&cudaFreeHost)> pinned(result,
                                                            cudaFreeHost);
    auto* status = reinterpret_cast<unsigned*>(result + n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(atoms.get(), host.atoms.data(),
                                   n * sizeof(Atom), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpyAsync(density.get(), g.rho.data(),
                                   size * sizeof(double),
                                   cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemsetAsync(totals.get(), 0, n * sizeof(double)));
    ATV_CUDA_CHECK(cudaMemsetAsync(invalid.get(), 0, sizeof(unsigned)));

    for (std::size_t offset = 0; offset < size; offset += capacity) {
        const int count = std::min(capacity, size - offset);
        const int tiles = (count + threads - 1) / threads;
        prepare_points<<<tiles, threads>>>(host.geometry, density.get(), offset,
                                           count, points.get(), invalid.get());
        ATV_CUDA_CHECK(cudaGetLastError());
        normalize<<<dim3(tiles_per_point, tiles), threads>>>(
            atoms.get(), n, count, points.get(), parts.get());
        ATV_CUDA_CHECK(cudaGetLastError());
        if (tiles_per_point > 1) {
            merge_tiles<<<count, 32>>>(points.get(), parts.get(),
                                       tiles_per_point);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        populations<<<dim3(n, tiles), threads>>>(atoms.get(), points.get(),
                                                 count, partial.get());
        ATV_CUDA_CHECK(cudaGetLastError());
        accumulate<<<n, threads>>>(atoms.get(), partial.get(), tiles,
                                   totals.get(), offset + count == size,
                                   host.charge.scale());
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(result, totals.get(), n * sizeof(double),
                                   cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpyAsync(status, invalid.get(), sizeof(unsigned),
                                   cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    HirshfeldGrid::validate_result(*status, {result, n});
    return {result, result + n};
}
} // namespace ATV::cuda
