#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/internal/voronoi_snapshot.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/observe/voronoi_volume.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <string>

namespace ATV::cuda {
namespace {
constexpr int threads = 128;
constexpr int max_planes = 512;
constexpr int max_vertices = 64;

struct Point {
    double v[3];
};

struct Grid {
    Point length;
    int bins[3];

    __device__ int bin(double x, int d) const {
        if (x < 0)
            x += length.v[d];
        return min(bins[d] - 1, int(x / length.v[d] * bins[d]));
    }
};

__global__ void index_sites(int n, Grid g, const StorageReal* xyz, Point* sites,
                            int* keys, int* rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int key = 0;
    for (int d = 0; d < 3; ++d) {
        double l = g.length.v[d], x = xyz[d * n + i];
        // Only bin lookup needs [0,L). Keep the signed remainder so a
        // small negative separation survives at the coincidence cutoff.
        x = fmod(x, l);
        sites[i].v[d] = x;
        key = key * g.bins[d] + g.bin(x, d);
    }
    keys[i] = key;
    rows[i] = i;
}

__global__ void bin_ranges(int n, const int* keys, int* begin, int* end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int key = keys[i];
    if (i == 0 || key != keys[i - 1])
        begin[key] = i;
    if (i + 1 == n || key != keys[i + 1])
        end[key] = i + 1;
}

// The image displacement a encodes the half space a.p <= |a|²/2.
struct Plane {
    Point a;
    double half_norm2;
};

// Project along the largest normal component. The other two coordinates
// start in the exact bounding rectangle of the self-image cuboid.
__device__ double face_volume(const Plane* planes, int count, int face,
                              Point lengths, double& radius2, int* overflow,
                              double2* scratch, int capacity) {
    const Plane f = planes[face];
    int k = 0;
    for (int d = 1; d < 3; ++d)
        if (fabs(f.a.v[d]) > fabs(f.a.v[k]))
            k = d;
    int u = (k + 1) % 3, v = (k + 2) % 3;
    double h = f.half_norm2 / f.a.v[k], a = f.a.v[u] / f.a.v[k],
           b = f.a.v[v] / f.a.v[k];
    double x = lengths.v[u] * 0.5, y = lengths.v[v] * 0.5;
    double2* polygon[] = {scratch, scratch + capacity};
    polygon[0][0] = {-x, -y};
    polygon[0][1] = {x, -y};
    polygon[0][2] = {x, y};
    polygon[0][3] = {-x, y};
    int size = 4, side = 0;
    for (int j = 0; j < count; ++j) {
        if (j == face)
            continue;
        Plane p = planes[j];
        // Substitute z = h - a*x - b*y into this bisector.
        double A = p.a.v[u] - p.a.v[k] * a, B = p.a.v[v] - p.a.v[k] * b;
        double C = p.half_norm2 - p.a.v[k] * h;
        double eps = 1e-9 * sqrt(2 * p.half_norm2);
        auto prev = polygon[side][size - 1];
        double last = A * prev.x + B * prev.y - C;
        int m = 0;
        for (int i = 0; i < size; ++i) {
            auto cur = polygon[side][i];
            double dist = A * cur.x + B * cur.y - C;
            if ((last < -eps && dist > eps) || (last > eps && dist < -eps)) {
                double t = last / (last - dist);
                if (m == capacity) {
                    atomicExch(overflow, 1);
                    return 0;
                }
                polygon[1 - side][m++] = {prev.x + t * (cur.x - prev.x),
                                          prev.y + t * (cur.y - prev.y)};
            }
            if (dist <= eps) {
                if (m == capacity) {
                    atomicExch(overflow, 1);
                    return 0;
                }
                polygon[1 - side][m++] = cur;
            }
            last = dist;
            prev = cur;
        }
        if (m < 3)
            return 0;
        side = 1 - side;
        size = m;
    }
    double area2 = 0;
    auto prev = polygon[side][size - 1];
    for (int i = 0; i < size; ++i) {
        auto cur = polygon[side][i];
        double z = h - a * cur.x - b * cur.y;
        radius2 = fmax(radius2, cur.x * cur.x + cur.y * cur.y + z * z);
        area2 += prev.x * cur.y - prev.y * cur.x;
        prev = cur;
    }
    // The projection Jacobian cancels the normal length in the pyramid height.
    return fabs(h * area2) / 6;
}

struct CellMeasure {
    double radius2, volume;
};

struct MergeMeasure {
    __device__ CellMeasure operator()(CellMeasure a, CellMeasure b) const {
        return {fmax(a.radius2, b.radius2), a.volume + b.volume};
    }
};

template <int lanes>
__device__ void clip_cell(Grid g, double range, double diagonal,
                          const Point* sites, const int* begin, const int* end,
                          const int* rows, double* out, int* collision, int row,
                          Plane* planes, int limit, double2* polygon,
                          int capacity, int* queue) {

    __shared__ int count, overflow;
    using Reduce = cub::BlockReduce<CellMeasure, lanes>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ CellMeasure cell;
    int lane = threadIdx.x;
    Point origin = sites[row];
    if (lane < 6) {
        double l = g.length.v[lane / 2];
        Plane p{{}, 0.5 * l * l};
        p.a.v[lane / 2] = (lane % 2 ? l : -l);
        planes[lane] = p;
    }
    while (true) {
        if (lane == 0) {
            count = 6;
            overflow = 0;
        }
        __syncthreads();
        int width[3], start[3], total = 1;
        for (int d = 0; d < 3; ++d) {
            int n = g.bins[d];
            int span = int(ceil(fmin(1., range / g.length.v[d]) * n));
            width[d] = 2 * span + 1;
            start[d] = g.bin(origin.v[d], d) - span;
            total *= width[d];
        }
        for (int idx = lane; idx < total; idx += lanes) {
            int q = idx, key = 0;
            int shift[3];
            for (int d = 0; d < 3; ++d) {
                int bin = start[d] + q % width[d], n = g.bins[d];
                q /= width[d];
                int image = (bin >= n) - (bin < 0);
                shift[d] = image - (origin.v[d] < 0);
                key = key * n + bin - image * n;
            }
            for (int pos = begin[key]; pos < end[key]; ++pos) {
                int j = rows[pos];
                if (j == row)
                    continue;
                Point a;
                double r2 = 0;
                for (int d = 0; d < 3; ++d) {
                    // Combine the bin image and both wraps in whole periods
                    // before translating the relative coordinate.
                    double x = sites[j].v[d];
                    int periods = shift[d] + (x < 0);
                    double dx = (x - origin.v[d]) + periods * g.length.v[d];
                    a.v[d] = dx;
                    r2 += dx * dx;
                }
                if (r2 < 1e-12) {
                    atomicMin(collision + row, j);
                    continue;
                }
                // At |dx| >= L, shifting that image one period toward
                // the origin is at least as close everywhere inside
                // the self-image cuboid. Exclude even exact tangencies
                // to avoid spurious sliver faces in thin boxes.
                if (fabs(a.v[0]) >= g.length.v[0]
                    || fabs(a.v[1]) >= g.length.v[1]
                    || fabs(a.v[2]) >= g.length.v[2] || r2 > range * range)
                    continue;
                int slot = atomicAdd(&count, 1);
                if (slot < limit)
                    planes[slot] = {a, 0.5 * r2};
            }
        }
        __syncthreads();
        if (count <= limit) {
            CellMeasure local{};
            for (int i = lane; i < count; i += lanes)
                local.volume +=
                    face_volume(planes, count, i, g.length, local.radius2,
                                &overflow, polygon, capacity);
            auto aggregate = Reduce(scratch).Reduce(local, MergeMeasure{});
            if (!lane)
                cell = aggregate;
            __syncthreads();
        }
        if (count > limit || overflow) {
            if (!lane) {
                if (queue)
                    queue[1 + atomicAdd(queue, 1)] = row;
                else
                    out[row] = -1;
            }
            return;
        }
        if (range >= diagonal || 4 * cell.radius2 <= range * range) {
            if (!lane)
                out[row] = cell.volume;
            return;
        }
        range = fmin(diagonal, 2 * range);
        __syncthreads();
    }
}

__global__ void volumes_kernel(Grid g, double range, double diagonal,
                               const Point* sites, const int* begin,
                               const int* end, const int* rows, double* out,
                               int* collision, int* queue) {
    __shared__ Plane planes[max_planes];
    double2 polygon[2 * max_vertices];
    clip_cell<threads>(g, range, diagonal, sites, begin, end, rows, out,
                       collision, blockIdx.x, planes, max_planes, polygon,
                       max_vertices, queue);
}

// At most two undominated images per axis per other site. Each
// half-space can add at most one vertex to a convex rectangle.
constexpr int spill_threads = 32;
__global__ void retry_cells(Grid g, double range, double diagonal,
                            const Point* sites, const int* begin,
                            const int* end, const int* rows, double* out,
                            int* collision, const int* queue, Plane* planes,
                            int limit, double2* polygons, int capacity,
                            int* next) {
    auto block = size_t(blockIdx.x);
    auto lane = block * spill_threads + threadIdx.x;
    for (int i = blockIdx.x; i < queue[0]; i += gridDim.x) {
        clip_cell<spill_threads>(
            g, range, diagonal, sites, begin, end, rows, out, collision,
            queue[i + 1], planes + block * limit, limit,
            polygons + lane * 2 * capacity, capacity, next);
        __syncthreads();
    }
}
} // namespace

std::vector<double> VoronoiVolume::volumes(const cpu::Frame& frame) const {
    cpu::internal::validate_voronoi_snapshot(frame);
    int n = frame.nlocal();
    Grid grid{{{frame.box.length(0), frame.box.length(1), frame.box.length(2)}},
              {}};
    const auto& l = grid.length.v;
    double spacing = std::cbrt(l[0] * l[1] * l[2] / n);
    double diagonal = std::hypot(l[0], l[1], l[2]);
    int bins = 1;
    for (int d = 0; d < 3; ++d) {
        grid.bins[d] =
            std::clamp(int(std::min(double(n), l[d] / spacing)), 1, n / bins);
        bins *= grid.bins[d];
    }
    if (n > (INT_MAX - 10) / 8)
        throw std::length_error("VoronoiVolume: too many image planes");
    const int max_images = 6 + 8 * (n - 1);
    const auto stride = [](int planes, int vertices) {
        return sizeof(Plane) * planes
               + sizeof(double2) * 2 * vertices * spill_threads;
    };
    // Reuse the same arena at every tier. Only the last tier needs to
    // accommodate a cell bounded by all possible image planes.
    const auto largest = stride(max_images, max_images + 4);
    const auto arena = std::clamp(size_t{128} << 20, largest, largest * n);
    const auto bytes = n * sizeof(StorageReal);
    double* data = nullptr;
    ATV_CUDA_CHECK(
        device_malloc(&data, arena + 4ULL * n * sizeof(double) + 3 * bytes
                                 + (2ULL * bins + 7ULL * n + 2) * sizeof(int)));
    std::unique_ptr<double, decltype(&cudaFree)> storage(data, cudaFree);
    auto* planes = reinterpret_cast<Plane*>(data);
    auto* sites = reinterpret_cast<Point*>(data + arena / sizeof(double));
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
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes_sort, keys,
                                                   sorted, rows, order, n));
    unsigned char* temp = nullptr;
    ATV_CUDA_CHECK(device_malloc(&temp, bytes_sort));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> workspace(temp,
                                                                  cudaFree);

    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz, frame.span(kAtom_x).data(), bytes,
                                   cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz + n, frame.span(kAtom_y).data(), bytes,
                                   cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpyAsync(xyz + 2 * n, frame.span(kAtom_z).data(),
                                   bytes, cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemsetAsync(begin, 0, 2ULL * bins * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemsetAsync(queue, 0, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemsetAsync(collision, 0x7f, n * sizeof(int)));
    int groups = (n + threads - 1) / threads;
    index_sites<<<groups, threads>>>(n, grid, xyz, sites, keys, rows);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes_sort, keys,
                                                   sorted, rows, order, n));
    bin_ranges<<<groups, threads>>>(n, sorted, begin, end);
    ATV_CUDA_CHECK(cudaGetLastError());
    // Start with twice the circumradius of a cube of volume V/N.
    // clip_cell expands this bound whenever the actual vertices require it.
    double range = std::max(1e-6, std::sqrt(3.0) * spacing);
    volumes_kernel<<<n, threads>>>(grid, range, diagonal, sites, begin, end,
                                   order, out, collision, queue);
    ATV_CUDA_CHECK(cudaGetLastError());
    auto* next = queue + n + 1;
    int limit = std::min(2 * max_planes, max_images);
    int capacity = std::min(2 * max_vertices, max_images + 4);
    while (true) {
        const int blocks = std::min(size_t(n), arena / stride(limit, capacity));
        auto* polygons =
            reinterpret_cast<double2*>(planes + size_t(blocks) * limit);
        bool last = limit == max_images && capacity >= max_images + 4;
        if (!last)
            ATV_CUDA_CHECK(cudaMemsetAsync(next, 0, sizeof(int)));
        retry_cells<<<blocks, spill_threads>>>(
            grid, range, diagonal, sites, begin, end, order, out, collision,
            queue, planes, limit, polygons, capacity, last ? nullptr : next);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (last)
            break;
        std::swap(queue, next);
        limit = std::min<long long>(4LL * limit, max_images);
        capacity = std::min(4LL * capacity, 4LL + max_images);
    }
    std::vector<double> result(n);
    std::vector<int> partner(n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(result.data(), out, n * sizeof(double),
                                   cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpyAsync(partner.data(), collision, n * sizeof(int),
                                   cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    for (int i = 0; i < n; ++i)
        if (partner[i] < n)
            throw std::runtime_error("VoronoiVolume: coincident sites (rows "
                                     + std::to_string(i) + ", "
                                     + std::to_string(partner[i]) + ")");
    for (double value : result)
        if (!(value > 0 && std::isfinite(value)))
            throw std::runtime_error(
                "VoronoiVolume: cell workspace exhausted or invalid volume");
    return result;
}
} // namespace ATV::cuda
