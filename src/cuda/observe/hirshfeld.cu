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
using Atom = cpu::internal::HirshfeldGrid::Atom;
constexpr int threads = 128;
constexpr int batch_size = 65536;

struct Grid {
    double ox, oy, oz, dx, dy, dz, volume;
    int ny, nz;
};

struct Point {
    double x, y, z, peak, scale;

    __device__ double log_density(const Atom& a) const {
        const double dx = x - a.x, dy = y - a.y, dz = z - a.z;
        return (a.log_norm - a.beta * (dx * dx + dy * dy)) - a.beta * (dz * dz);
    }
};

__global__ void normalize(Grid grid, const Atom* atoms, int n,
                          const double* rho, std::size_t offset, int count,
                          Point* points, unsigned* invalid) {
    __shared__ Atom tile[threads];
    const int i = blockIdx.x * threads + threadIdx.x;
    Point p{};
    double density = 0;
    if (i < count) {
        const auto index = offset + i;
        const auto row = index / grid.nz;
        p.x = grid.ox + (row / grid.ny) * grid.dx;
        p.y = grid.oy + (row % grid.ny) * grid.dy;
        p.z = grid.oz + (index % grid.nz) * grid.dz;
        density = rho[index];
        if (!isfinite(density) || density < 0) {
            atomicOr(invalid, 1u);
            density = 0;
        }
    }
    // All lanes load the tile, including inactive lanes in the final block.
    double sum = 0;
    for (unsigned base = 0; base < n; base += threads) {
        const unsigned a = base + threadIdx.x;
        if (a < n)
            tile[threadIdx.x] = atoms[a];
        __syncthreads();
        if (density > 0) {
            const int size = min(threads, n - static_cast<int>(base));
            for (int j = 0; j < size; ++j) {
                const double w = p.log_density(tile[j]);
                if (sum == 0 || w > p.peak) {
                    sum = sum == 0 ? 1 : sum * exp(p.peak - w) + 1;
                    p.peak = w;
                } else {
                    sum += exp(w - p.peak);
                }
            }
        }
        __syncthreads();
    }
    if (i < count) {
        p.scale = density > 0 ? density * grid.volume / sum : 0;
        points[i] = p;
    }
}

using Reduce = cub::BlockReduce<double, threads>;
__global__ void populations(const Atom* atoms, const Point* points, int count,
                            double* partial) {
    __shared__ Reduce::TempStorage storage;
    const int i = blockIdx.y * threads + threadIdx.x;
    double value = 0;
    if (i < count) {
        const auto p = points[i];
        if (p.scale != 0)
            value = exp(p.log_density(atoms[blockIdx.x]) - p.peak) * p.scale;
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
    ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, decltype(&cudaFree)>(ptr, cudaFree);
}
} // namespace

std::vector<double> hirshfeld_charge(const cpu::Frame& frame,
                                     const cpu::DensityGrid& g,
                                     std::span<const double> beta) {
    const cpu::internal::HirshfeldGrid host(frame, g, beta);
    const Grid grid{host.origin[0], host.origin[1], host.origin[2],
                    host.step[0],   host.step[1],   host.step[2],
                    host.volume,    g.ny,           g.nz};
    const auto n = host.atoms.size();
    const auto size = g.rho.size();
    const auto capacity = std::min<std::size_t>(size, batch_size);
    auto atoms = buffer<Atom>(n);
    auto density = buffer<double>(size);
    auto points = buffer<Point>(capacity);
    auto partial = buffer<double>(n * ((capacity + threads - 1) / threads));
    auto totals = buffer<double>(n);
    auto invalid = buffer<unsigned>(1);
    double* result = nullptr;
    ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&result),
                                  n * sizeof(double) + sizeof(unsigned)));
    std::unique_ptr<double, decltype(&cudaFreeHost)> pinned(result,
                                                            cudaFreeHost);
    auto* status = reinterpret_cast<unsigned*>(result + n);
    cudaStream_t stream = nullptr;
    ATV_CUDA_CHECK(cudaMemcpyAsync(atoms.get(), host.atoms.data(),
                                   n * sizeof(Atom), cudaMemcpyHostToDevice,
                                   stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(density.get(), g.rho.data(),
                                   size * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(totals.get(), 0, n * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(invalid.get(), 0, sizeof(unsigned), stream));

    for (std::size_t offset = 0; offset < size; offset += capacity) {
        const int count = std::min(capacity, size - offset);
        const int tiles = (count + threads - 1) / threads;
        normalize<<<tiles, threads, 0, stream>>>(grid, atoms.get(), n,
                                                 density.get(), offset, count,
                                                 points.get(), invalid.get());
        ATV_CUDA_CHECK(cudaGetLastError());
        populations<<<dim3(n, tiles), threads, 0, stream>>>(
            atoms.get(), points.get(), count, partial.get());
        ATV_CUDA_CHECK(cudaGetLastError());
        accumulate<<<n, threads, 0, stream>>>(
            atoms.get(), partial.get(), tiles, totals.get(),
            offset + count == size, host.charge.scale());
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(result, totals.get(), n * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(status, invalid.get(), sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (*status)
        throw std::invalid_argument(
            "hirshfeld: supply finite nonnegative electron density");
    if (!std::all_of(result, result + n,
                     [](double q) { return std::isfinite(q); }))
        throw std::overflow_error("hirshfeld: nonfinite charge");
    return {result, result + n};
}
} // namespace ATV::cuda
