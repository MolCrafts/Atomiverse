#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/observe/internal/voronoi_face.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/internal/voronoi_snapshot.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/observe/voronoi_volume.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>

namespace ATV::cuda
{
namespace
{
using observe::internal::VoronoiPlane;
using observe::internal::VoronoiPoint;
using observe::internal::VoronoiSite;
using observe::internal::VoronoiWide;
constexpr int threads = 128;
constexpr int max_planes = 512;
constexpr int max_vertices = 64;

struct Grid
{
    BoxGeometry<double> box;
    int bins[3];
    int sites;
};

__global__ void index_sites(Grid g, const StorageReal* xyz, VoronoiSite* sites, int* keys, int* rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.sites)
        return;
    int key = 0;
    for (int d = 0; d < 3; ++d)
        key = key * g.bins[d] + sites[i].index(d, xyz[d * g.sites + i], g.box.length(d), g.bins[d]);
    keys[i] = key;
    rows[i] = i;
}

__global__ void bin_ranges(int n, const int* keys, int* begin, int* end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int key = keys[i];
    if (i == 0 || key != keys[i - 1])
        begin[key] = i;
    if (i + 1 == n || key != keys[i + 1])
        end[key] = i + 1;
}

struct CellMeasure
{
    double radius2, volume;
};

struct MergeMeasure
{
    __device__ CellMeasure operator()(CellMeasure a, CellMeasure b) const
    {
        return {fmax(a.radius2, b.radius2), a.volume + b.volume};
    }
};

template <class T>
__device__ bool collect_planes(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                               const int* end, const int* rows, int* collision, int row, VoronoiPlane<T>* planes,
                               int limit, int* count, bool& isolated)
{
    int close = 0;
    const auto& origin = sites[row];
    int width[3];
    int start[3];
    int total = 1;
    for (int d = 0; d < 3; ++d)
    {
        origin.window(d, range, g.box.length(d), g.bins[d], start[d], width[d]);
        total *= width[d];
    }
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x)
    {
        int q = idx;
        int key = 0;
        for (int d = 0; d < 3; ++d)
        {
            const int bin = start[d] + q % width[d];
            const int n = g.bins[d];
            q /= width[d];
            key = key * n + VoronoiSite::wrap_bin(bin, n);
        }
        for (int pos = begin[key]; pos < end[key]; ++pos)
        {
            int j = rows[pos];
            if (j == row)
                continue;
            const auto add = [&](T x, T y, T z, double r) {
                const int slot = atomicAdd(count, 1);
                if (slot < limit)
                    planes[slot] = {{x, y, z}, T(0.5) * (x * x + y * y + z * z)};
                if constexpr (std::is_same_v<T, double>)
                    close += VoronoiSite::needs_refinement(r, diagonal);
            };
            if (!origin.visit_images<T>(sites[j], g.box, range, add, isolated))
                atomicMin(collision + row, j);
        }
    }
    // Distinguish one isolated cut from competing cuts, including
    // multiple neighbors found by the same thread in one bin.
    const int active = __syncthreads_count(close != 0);
    if constexpr (std::is_same_v<T, double>)
    {
        isolated = active == 1 && !__syncthreads_or(close > 1);
        for (int d = 0; d < 3; ++d)
        {
            if (VoronoiSite::needs_refinement(g.box.length(d), diagonal))
                return true;
        }
    }
    return active != 0;
}

template <int lanes, class T>
__device__ void clip_cell(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                          const int* end, const int* rows, double* out, int* collision, int row,
                          VoronoiPlane<T>* planes, int limit, VoronoiPoint<T>* polygon, int capacity, int* queue,
                          bool isolated = false)
{
    __shared__ int count;
    using Reduce = cub::BlockReduce<CellMeasure, lanes>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ CellMeasure cell;
    int lane = threadIdx.x;
    while (true)
    {
        if (lane < 6)
        {
            double l = g.box.length(lane / 2);
            VoronoiPlane<T> p{{}, T(0.5) * T(l) * T(l)};
            p.nrm[lane / 2] = T(lane % 2 ? l : -l);
            planes[lane] = p;
        }
        if (lane == 0)
            count = 6;
        __syncthreads();
        const bool close = collect_planes(g, range, diagonal, sites, begin, end, rows, collision, row, planes, limit,
                                          &count, isolated);
        // The final retrieval reports this pair before inspecting volumes.
        if (collision[row] < g.sites)
        {
            if (!lane)
                out[row] = 0;
            return;
        }
        // The retry kernel re-collects from the input sites with
        // compensated coordinates, including all previous shells.
        bool retry = close || count > limit;
        if (!retry)
        {
            CellMeasure local{};
            for (int i = lane; i < count; i += lanes)
            {
                const double contribution = face_volume(planes, count, i, g.box, local.radius2, polygon, capacity);
                if (contribution < 0)
                {
                    retry = true;
                    break;
                }
                local.volume += contribution;
            }
            auto aggregate = Reduce(scratch).Reduce(local, MergeMeasure{});
            if (!lane)
                cell = aggregate;
            // Publish the reduction and discard it if any face needs a retry.
            retry = __syncthreads_or(static_cast<int>(retry)) != 0;
        }
        if (retry)
        {
            if (!lane)
            {
                if (queue)
                {
                    // Until this row finishes, its output slot holds the
                    // search radius. Its sign records an isolated close cut.
                    out[row] = isolated ? -range : range;
                    queue[1 + atomicAdd(queue, 1)] = row;
                }
                else
                {
                    out[row] = -1;
                }
            }
            return;
        }
        if (range >= diagonal || 4 * cell.radius2 * (1 + 16 * DBL_EPSILON) <= range * range)
        {
            if (!lane)
                out[row] = cell.volume;
            return;
        }
        range = fmin(diagonal, 2 * range);
        __syncthreads();
    }
}

__global__ void volumes_kernel(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                               const int* end, const int* rows, double* out, int* collision, int* queue)
{
    __shared__ VoronoiPlane<double> planes[max_planes];
    VoronoiPoint<double> polygon[2 * max_vertices];
    clip_cell<threads>(g, range, diagonal, sites, begin, end, rows, out, collision, blockIdx.x, planes, max_planes,
                       polygon, max_vertices, queue);
}

// At most two undominated images per axis per other site. Each
// half-space can add at most one vertex to a convex rectangle.
constexpr int spill_threads = 32;
__global__ void retry_cells(Grid g, double diagonal, const VoronoiSite* sites, const int* begin, const int* end,
                            const int* rows, double* out, int* collision, const int* queue,
                            VoronoiPlane<VoronoiWide>* planes, int limit, VoronoiPoint<VoronoiWide>* polygons,
                            int capacity, int* next)
{
    auto block = static_cast<size_t>(blockIdx.x);
    auto lane = block * spill_threads + threadIdx.x;
    for (int i = blockIdx.x; i < queue[0]; i += gridDim.x)
    {
        const int row = queue[i + 1];
        const double radius = out[row];
        clip_cell<spill_threads>(g, std::abs(radius), diagonal, sites, begin, end, rows, out, collision, row,
                                 planes + block * limit, limit, polygons + lane * 2 * capacity, capacity, next,
                                 radius < 0);
        __syncthreads();
    }
}
} // namespace

std::vector<double> VoronoiVolume::volumes(const cpu::Frame& frame) const
{
    cpu::internal::validate_voronoi_snapshot(frame);
    int n = frame.nlocal();
    Box box{};
    double cell[9];
    for (int i = 0; i < 9; ++i)
        cell[i] = frame.box.cell()(i / 3, i % 3);
    box.assign_cell(cell);
    Grid grid{box.as<double>(), {}, n};
    double spacing = std::cbrt(box.volume() / n);
    double diagonal = std::hypot(box.length(0), box.length(1), box.length(2));
    const int bins = cpu::internal::voronoi_bins(frame, spacing, grid.bins);
    if (n > (INT_MAX - 10) / 8)
        throw std::length_error("VoronoiVolume: too many image planes");
    const int max_images = 6 + 8 * (n - 1);
    const auto stride = [](int planes, int vertices) {
        return sizeof(VoronoiPlane<VoronoiWide>) * planes +
               sizeof(VoronoiPoint<VoronoiWide>) * 2 * vertices * spill_threads;
    };
    // Reuse the same arena at every tier. Only the last tier needs to
    // accommodate a cell bounded by all possible image planes.
    const auto largest = stride(max_images, max_images + 4);
    constexpr size_t budget = size_t{128} << 20;
    const auto arena = largest >= budget ? largest : std::min(budget, largest * n);
    const auto bytes = n * sizeof(StorageReal);
    unsigned char* data = nullptr;
    ATV_CUDA_CHECK(device_malloc(&data, arena + n * (sizeof(VoronoiSite) + sizeof(double)) + 3 * bytes +
                                            (2ULL * bins + 7ULL * n + 2) * sizeof(int)));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> storage(data, cudaFree);
    auto* planes = reinterpret_cast<VoronoiPlane<VoronoiWide>*>(data);
    auto* sites = reinterpret_cast<VoronoiSite*>(data + arena);
    auto* out = reinterpret_cast<double*>(sites + n);
    auto* xyz = reinterpret_cast<StorageReal*>(out + n);
    auto* begin = reinterpret_cast<int*>(xyz + 3 * n);
    auto* end = begin + bins;
    auto* keys = end + bins;
    auto* rows = keys + n;
    auto* sorted = rows + n;
    auto* order = sorted + n;
    auto* collision = order + n;
    auto* queue = collision + n;
    size_t bytes_sort = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes_sort, keys, sorted, rows, order, n));
    unsigned char* temp = nullptr;
    ATV_CUDA_CHECK(device_malloc(&temp, bytes_sort));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> workspace(temp, cudaFree);

    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz, frame.span(kAtom_x).data(), bytes, cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz + n, frame.span(kAtom_y).data(), bytes, cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz + 2 * n, frame.span(kAtom_z).data(), bytes, cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemsetAsync(begin, 0, 2ULL * bins * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemsetAsync(queue, 0, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemsetAsync(collision, 0x7f, n * sizeof(int)));
    int groups = (n + threads - 1) / threads;
    index_sites<<<groups, threads>>>(grid, xyz, sites, keys, rows);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes_sort, keys, sorted, rows, order, n));
    bin_ranges<<<groups, threads>>>(n, sorted, begin, end);
    ATV_CUDA_CHECK(cudaGetLastError());
    // Start with twice the circumradius of a cube of volume V/N.
    // clip_cell expands this bound whenever the actual vertices require it.
    double range = std::max(VoronoiSite::kCoincident, std::numbers::sqrt3 * spacing);
    volumes_kernel<<<n, threads>>>(grid, range, diagonal, sites, begin, end, order, out, collision, queue);
    ATV_CUDA_CHECK(cudaGetLastError());
    auto* next = queue + n + 1;
    int limit = std::min(2 * max_planes, max_images);
    int capacity = std::min(2 * max_vertices, max_images + 4);
    while (true)
    {
        const int blocks = static_cast<int>(std::min(static_cast<size_t>(n), arena / stride(limit, capacity)));
        auto* polygons = reinterpret_cast<VoronoiPoint<VoronoiWide>*>(planes + static_cast<size_t>(blocks) * limit);
        bool last = limit == max_images && capacity >= max_images + 4;
        if (!last)
            ATV_CUDA_CHECK(cudaMemsetAsync(next, 0, sizeof(int)));
        retry_cells<<<blocks, spill_threads>>>(grid, diagonal, sites, begin, end, order, out, collision, queue, planes,
                                               limit, polygons, capacity, last ? nullptr : next);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (last)
            break;
        std::swap(queue, next);
        limit = static_cast<int>(std::min<long long>(4LL * limit, max_images));
        capacity = static_cast<int>(std::min(4LL * capacity, 4LL + max_images));
    }
    std::vector<double> result(n);
    std::vector<int> partner(n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(result.data(), out, n * sizeof(double), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpyAsync(partner.data(), collision, n * sizeof(int), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    for (int i = 0; i < n; ++i)
    {
        if (partner[i] < n)
        {
            throw std::runtime_error("VoronoiVolume: coincident sites (rows " + std::to_string(i) + ", " +
                                     std::to_string(partner[i]) + ")");
        }
    }
    for (double value : result)
    {
        if (!(value > 0 && std::isfinite(value)))
            throw std::runtime_error("VoronoiVolume: cell workspace exhausted or invalid volume");
    }
    return result;
}
} // namespace ATV::cuda
