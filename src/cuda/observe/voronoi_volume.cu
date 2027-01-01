#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/observe/internal/voronoi_site.h"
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
using observe::internal::VoronoiShear;
using observe::internal::VoronoiSite;
constexpr int threads = 128;
constexpr int max_planes = 512;
constexpr int max_vertices = 64;

struct Point
{
    double v[3];
};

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

// The image displacement a encodes the half space a.p <= |a|²/2.
struct Plane
{
    Point a;
    double half_norm2;
};

// Project along the largest normal component. The other two coordinates
// start in the exact bounding rectangle of the self-image cuboid.
__device__ double face_volume(const Plane* planes, int count, int face, const BoxGeometry<double>& box,
                              const VoronoiShear& shear, double& radius2, int* overflow, double2* scratch, int capacity)
{
    const Plane f = planes[face];
    int k = VoronoiShear::dominant_axis<3>(f.a.v);
    // Keep the narrow coordinate when the transverse terms can
    // cancel the offset. Otherwise solving for k leaves at least
    // half the offset and avoids division by a tiny coefficient.
    if (k == shear.axis())
    {
        const int i = (k + 1) % 3;
        const int j = (k + 2) % 3;
        const double first = fabs(f.a.v[i]) * box.half_l[i];
        const double second = fabs(f.a.v[j]) * box.half_l[j];
        if (first + second >= 0.5 * f.half_norm2)
            k = first > second ? i : j;
    }
    const int u = (k + 1) % 3;
    const int v = (k + 2) % 3;
    const double inverse = 1 / f.a.v[k];
    const double h = f.half_norm2 / f.a.v[k];
    const double a = f.a.v[u] / f.a.v[k];
    const double b = f.a.v[v] / f.a.v[k];
    const double x = shear.extent(u, box.half_l);
    const double y = shear.extent(v, box.half_l);
    double2* polygon[] = {scratch, scratch + capacity};
    polygon[0][0] = {-x, -y};
    polygon[0][1] = {x, -y};
    polygon[0][2] = {x, y};
    polygon[0][3] = {-x, y};
    int size = 4;
    int side = 0;
    for (int j = 0; j < count; ++j)
    {
        if (j == face)
            continue;
        const Plane p = planes[j];
        const auto projected = [&](double value, double base) {
            return VoronoiShear::determinant(value, p.a.v[k], base, f.a.v[k]) * inverse;
        };
        const double A = projected(p.a.v[u], f.a.v[u]);
        const double B = projected(p.a.v[v], f.a.v[v]);
        double C = 0;
        double eps = 0;
        if (shear.axis() >= 0)
        {
            // The transformed normal is no longer the displacement.
            // Project the stored offset directly. A tolerance band can
            // otherwise keep an exterior vertex along a thin strip.
            C = projected(p.half_norm2, f.half_norm2);
        }
        else
        {
            // At the midpoint f.a/2 the slack is p.a dot (p.a - f.a)/2.
            // Subtract before multiplying for nearly coincident images.
            double slack = 0;
            for (int d = 0; d < 3; ++d)
                slack += p.a.v[d] * (p.a.v[d] - f.a.v[d]);
            C = 0.5 * (slack + A * f.a.v[u] + B * f.a.v[v]);
            eps = VoronoiSite::plane_tolerance(C, sqrt(A * A + B * B));
        }
        auto prev = polygon[side][size - 1];
        double last = A * prev.x + B * prev.y - C;
        int m = 0;
        for (int i = 0; i < size; ++i)
        {
            auto cur = polygon[side][i];
            double dist = A * cur.x + B * cur.y - C;
            const bool crossing = (last < -eps && dist > eps) || (last > eps && dist < -eps);
            const bool keep = dist <= eps;
            if (static_cast<int>(crossing) + static_cast<int>(keep) > capacity - m)
            {
                atomicExch(overflow, 1);
                return 0;
            }
            if (crossing)
            {
                const double first[]{prev.x, prev.y};
                const double second[]{cur.x, cur.y};
                const double normal[]{A, B};
                double point[2];
                VoronoiSite::intersect<2>(first, second, last, dist, normal, C, point);
                polygon[1 - side][m++] = {point[0], point[1]};
            }
            if (keep)
                polygon[1 - side][m++] = cur;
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
    for (int i = 0; i < size; ++i)
    {
        auto cur = polygon[side][i];
        double z = h - a * cur.x - b * cur.y;
        double point[3];
        point[u] = cur.x;
        point[v] = cur.y;
        point[k] = z;
        radius2 = fmax(radius2, shear.radius2(point));
        area2 += prev.x * cur.y - prev.y * cur.x;
        prev = cur;
    }
    // The projection Jacobian cancels the normal length in the pyramid height.
    return fabs(h * area2) / 6;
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

template <int lanes>
__device__ void collect_planes(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                               const int* end, const int* rows, int* collision, int row, Plane* planes, int limit,
                               int* count, int* closest)
{
    using Minimum = cub::BlockReduce<cub::KeyValuePair<int, double>, lanes>;
    __shared__ typename Minimum::TempStorage nearest;
    cub::KeyValuePair<int, double> best(-1, 2 * diagonal / VoronoiShear::kSpanRatio);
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
            const auto add = [&](double x, double y, double z, double r) {
                const int slot = atomicAdd(count, 1);
                if (slot < limit)
                {
                    planes[slot] = {{{x, y, z}}, 0.5 * r * r};
                    // Only oblique cuts can lose width to cancellation.
                    // An axial neighbor must not win the reduction.
                    if (r < best.value)
                    {
                        VoronoiShear candidate;
                        candidate.align(planes[slot].a.v, planes[slot].half_norm2, g.box);
                        if (candidate.axis() >= 0)
                            best = {slot, r};
                    }
                }
            };
            if (!origin.visit_images(sites[j], g.box, range, add))
                atomicMin(collision + row, j);
        }
    }
    const auto winner = Minimum(nearest).Reduce(best, cub::ArgMin{});
    if (!threadIdx.x)
        *closest = winner.key;
}

template <int lanes>
__device__ void clip_cell(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                          const int* end, const int* rows, double* out, int* collision, int row, Plane* planes,
                          int limit, double2* polygon, int capacity, int* queue)
{
    __shared__ int count, overflow, closest;
    using Reduce = cub::BlockReduce<CellMeasure, lanes>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ CellMeasure cell;
    int lane = threadIdx.x;
    while (true)
    {
        if (lane < 6)
        {
            double l = g.box.length(lane / 2);
            Plane p{{}, 0.5 * l * l};
            p.a.v[lane / 2] = (lane % 2 ? l : -l);
            planes[lane] = p;
        }
        if (lane == 0)
        {
            count = 6;
            overflow = 0;
        }
        __syncthreads();
        collect_planes<lanes>(g, range, diagonal, sites, begin, end, rows, collision, row, planes, limit, &count,
                              &closest);
        __syncthreads();
        // The final retrieval reports this pair before inspecting volumes.
        if (collision[row] < g.sites)
        {
            if (!lane)
                out[row] = 0;
            return;
        }
        if (count <= limit)
        {
            VoronoiShear shear;
            if (closest >= 0)
                shear.align(planes[closest].a.v, planes[closest].half_norm2, g.box);
            if (shear.axis() >= 0)
            {
                // All lanes must read the original closest plane first.
                __syncthreads();
                for (int i = lane; i < count; i += lanes)
                    shear.transform_normal(planes[i].a.v);
                __syncthreads();
            }
            CellMeasure local{};
            for (int i = lane; i < count; i += lanes)
            {
                local.volume +=
                    face_volume(planes, count, i, g.box, shear, local.radius2, &overflow, polygon, capacity);
            }
            auto aggregate = Reduce(scratch).Reduce(local, MergeMeasure{});
            if (!lane)
                cell = aggregate;
            __syncthreads();
        }
        if (count > limit || overflow)
        {
            if (!lane)
            {
                if (queue)
                {
                    queue[1 + atomicAdd(queue, 1)] = row;
                }
                else
                {
                    out[row] = -1;
                }
            }
            return;
        }
        if (range >= diagonal || 4 * cell.radius2 <= range * range)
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
    __shared__ Plane planes[max_planes];
    double2 polygon[2 * max_vertices];
    clip_cell<threads>(g, range, diagonal, sites, begin, end, rows, out, collision, blockIdx.x, planes, max_planes,
                       polygon, max_vertices, queue);
}

// At most two undominated images per axis per other site. Each
// half-space can add at most one vertex to a convex rectangle.
constexpr int spill_threads = 32;
__global__ void retry_cells(Grid g, double range, double diagonal, const VoronoiSite* sites, const int* begin,
                            const int* end, const int* rows, double* out, int* collision, const int* queue,
                            Plane* planes, int limit, double2* polygons, int capacity, int* next)
{
    auto block = static_cast<size_t>(blockIdx.x);
    auto lane = block * spill_threads + threadIdx.x;
    for (int i = blockIdx.x; i < queue[0]; i += gridDim.x)
    {
        clip_cell<spill_threads>(g, range, diagonal, sites, begin, end, rows, out, collision, queue[i + 1],
                                 planes + block * limit, limit, polygons + lane * 2 * capacity, capacity, next);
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
        return sizeof(Plane) * planes + sizeof(double2) * 2 * vertices * spill_threads;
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
    auto* planes = reinterpret_cast<Plane*>(data);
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
        auto* polygons = reinterpret_cast<double2*>(planes + static_cast<size_t>(blocks) * limit);
        bool last = limit == max_images && capacity >= max_images + 4;
        if (!last)
            ATV_CUDA_CHECK(cudaMemsetAsync(next, 0, sizeof(int)));
        retry_cells<<<blocks, spill_threads>>>(grid, range, diagonal, sites, begin, end, order, out, collision, queue,
                                               planes, limit, polygons, capacity, last ? nullptr : next);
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
