/// @file cuda/planewave/internal/periodic_dispersion.cu
/// @brief Device periodic dispersion, PBE-D3 and Grimme D2 (see
///        periodic_dispersion.cuh).
///
/// D2 is one kernel: each block streams one atom pair's lattice
/// translations (the pair grid of `DispersionGeometry` at the model's
/// cutoff), a self pair its positive half, and reduces energy, virial and
/// the two endpoint forces with the D3 two-body reduction (`Sum<2>`).
///
/// D3 layout. Atom pairs `left <= right` are packed triangularly
/// (`key = right (right + 1) / 2 + left`). Each pair owns a segment of
/// `capacity` coordination edges (the coordination grid of
/// `DispersionGeometry`):
/// a CUB block scan compacts the images within 40 Bohr into it, keeping the
/// displacement, its square and the coordination slope. Wrapping confines
/// every fractional offset to (−1, 1), so no translation outside the
/// coordination grid lies within 40 Bohr, even in a skew cell. The pair sum
/// streams the full pair grid (9000 Bohr²) without storing it.
///
/// For `i <= j <= k` the three-body kernel streams 16 × 16 tiles of the ij
/// and ik segments through shared memory; for j = k only the strict upper
/// triangle survives — the same translation orbits as the host list. Energy,
/// six virial lanes, endpoint forces and CN adjoints are reduced with CUB
/// and added with FP64 atomics; the chain pass consumes the completed
/// adjoints on the same stream.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/planewave/internal/periodic_dispersion.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/planewave/internal/d2.h"
#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::pw::internal {
namespace {
namespace math = ATV::pw::internal::d3;
namespace london = ATV::pw::internal::d2;
using ATV::pw::D3Damping;

constexpr int kThreads = 256;
/// Tile edge of the three-body kernel: one thread per tile entry.
constexpr int kTile = 16;
static_assert(kThreads == kTile * kTile, "one thread per triangle tile entry");
/// Blocks per (i, j) pair that stride over the three-body tiles.
constexpr int kTriangleBlocks = 512;

struct Site {
    double3 position; ///< Wrapped position [Bohr].
    int species;      ///< Index into the species-pair tables.
};
struct PairState {
    math::Coefficient coefficient; ///< Interpolated C6.
    int size;                      ///< Edges kept in the pair's segment.
};
struct Edge {
    double3 delta;  ///< Displacement left → image of right [Bohr].
    double squared; ///< |delta|² [Bohr²].
};
struct View {
    int count, images, capacity, species;
    const Site* sites;
    const double3* shifts;
    const math::D3Pair* tables;
    PairState* pairs;
    Edge* edges;
    double* slope;
    double* cn;
    double* lambda;
    double* output; ///< energy, six virial lanes, 3N forces (atomic units).
    int* error;
};

__host__ __device__ inline std::size_t key(int left, int right) {
    return std::size_t(right) * (right + 1) / 2 + left;
}

__device__ const math::D3Pair& table(const View& data, int left, int right) {
    return data.tables[data.sites[left].species * data.species
                       + data.sites[right].species];
}

__device__ double3 difference(double3 end, double3 start) {
    return {end.x - start.x, end.y - start.y, end.z - start.z};
}
__device__ double squared(double3 delta) {
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
}

/// Coordination scan: compact each pair's images within 40 Bohr and add the
/// coordination weights to both endpoints (twice for a self image).
__global__ void compact(View data, int3 small, int3 large) {
    const int left = blockIdx.y, right = blockIdx.x;
    if (right < left)
        return;
    const std::size_t index = key(left, right);
    const auto first = data.sites[left], second = data.sites[right];
    const auto offset = difference(second.position, first.position);
    const double covalent = table(data, left, right).covalent;
    using Scan = cub::BlockScan<int, kThreads>;
    __shared__ Scan::TempStorage scan;
    int size = 0;
    double cn = 0;
    for (int base = left == right ? data.capacity / 2 + 1 : 0;
         base < data.capacity; base += kThreads) {
        const int image = base + threadIdx.x;
        double3 delta{};
        if (image < data.capacity) {
            // Both odd grids are centred on their middle entry, z fastest:
            // read the short-grid translation out of the pair grid.
            const int plane = image / small.z;
            const int z = image % small.z - small.z / 2;
            const int y = plane % small.y - small.y / 2;
            const int x = plane / small.y - small.x / 2;
            const int index3 = (x * large.y + y) * large.z + z;
            const auto shift = data.shifts[data.images / 2 + index3];
            delta = {offset.x + shift.x, offset.y + shift.y,
                     offset.z + shift.z};
        }
        const double norm = squared(delta);
        if (image < data.capacity && norm == 0)
            atomicExch(data.error, 1);
        const int keep = norm > 0 && norm <= math::kCoordinationCutoff2;
        int prefix, total;
        Scan(scan).ExclusiveSum(keep, prefix, total);
        __syncthreads();
        if (keep) {
            const auto slot = index * data.capacity + size + prefix;
            data.edges[slot] = {delta, norm};
            const auto term = math::coordination(covalent, norm);
            cn += term.weight;
            data.slope[slot] = term.slope;
        }
        size += total;
    }
    using Reduce = cub::BlockReduce<double, kThreads>;
    __shared__ Reduce::TempStorage scratch;
    const double sum = Reduce(scratch).Sum(cn);
    if (!threadIdx.x) {
        data.pairs[index].size = size;
        atomicAdd(data.cn + left, left == right ? 2 * sum : sum);
        if (left != right)
            atomicAdd(data.cn + right, sum);
    }
}

__global__ void interpolate(View data) {
    const int index = blockIdx.x * kThreads + threadIdx.x;
    const int left = index / data.count, right = index % data.count;
    if (index < data.count * data.count && left <= right)
        data.pairs[key(left, right)].coefficient = math::interpolate(
            table(data, left, right), data.cn[left], data.cn[right]);
}

/// Register sums of one block over up to three sites.
template <int Sites>
struct Sum {
    double energy, virial[6], force[Sites][3], lambda[Sites];

    __device__ Sum operator+(const Sum& other) const {
        Sum result = *this;
        result.energy += other.energy;
        for (int lane = 0; lane < 6; ++lane)
            result.virial[lane] += other.virial[lane];
        for (int site = 0; site < Sites; ++site) {
            result.lambda[site] += other.lambda[site];
            for (int axis = 0; axis < 3; ++axis)
                result.force[site][axis] += other.force[site][axis];
        }
        return result;
    }

    __device__ void edge(int from, int to, double3 delta, double radial,
                         math::Coefficient coefficient, double adjoint) {
        lambda[from] += adjoint * coefficient.first;
        lambda[to] += adjoint * coefficient.second;
        const double components[] = {delta.x, delta.y, delta.z};
        for (int axis = 0; axis < 3; ++axis) {
            const double value = radial * components[axis];
            force[from][axis] += value;
            force[to][axis] -= value;
            virial[axis] -= value * components[axis];
        }
        virial[3] -= radial * delta.x * delta.y;
        virial[4] -= radial * delta.x * delta.z;
        virial[5] -= radial * delta.y * delta.z;
    }

    __device__ void flush(View data, int left, int right, int last = 0) const {
        using Reduce = cub::BlockReduce<Sum, kThreads>;
        __shared__ typename Reduce::TempStorage scratch;
        const Sum total = Reduce(scratch).Sum(*this);
        if (!threadIdx.x) {
            atomicAdd(data.output, total.energy);
            for (int lane = 0; lane < 6; ++lane)
                atomicAdd(data.output + 1 + lane, total.virial[lane]);
            const int ids[] = {left, right, last};
            for (int site = 0; site < Sites; ++site) {
                if (total.lambda[site] != 0)
                    atomicAdd(data.lambda + ids[site], total.lambda[site]);
                for (int axis = 0; axis < 3; ++axis)
                    atomicAdd(data.output + 7 + 3 * ids[site] + axis,
                              total.force[site][axis]);
            }
        }
        __syncthreads();
    }
};

/// Two-body sum (`Chain = false`) or the coordination chain rule over the
/// compacted edges (`Chain = true`).
template <bool Chain>
__global__ void pairs(View data, D3Damping damping) {
    const int left = blockIdx.z, right = blockIdx.y;
    if (right < left)
        return;
    const std::size_t index = key(left, right);
    const auto pair = data.pairs[index];
    const auto& reference = table(data, left, right);
    const auto offset =
        difference(data.sites[right].position, data.sites[left].position);
    Sum<2> sum{};
    const int begin = !Chain && left == right ? data.images / 2 + 1 : 0;
    const int end = Chain ? pair.size : data.images;
    if (begin + blockIdx.x * kThreads >= end)
        return;
    for (int item = begin + blockIdx.x * kThreads + threadIdx.x; item < end;
         item += gridDim.x * kThreads) {
        if constexpr (Chain) {
            const auto slot = index * data.capacity + item;
            const double radial =
                (data.lambda[left] + data.lambda[right]) * data.slope[slot];
            sum.edge(0, 1, data.edges[slot].delta, radial, {}, 0);
        } else {
            const auto shift = data.shifts[item];
            const double3 delta{offset.x + shift.x, offset.y + shift.y,
                                offset.z + shift.z};
            const double norm = squared(delta);
            if (norm > math::kPairCutoff2 || norm == 0)
                continue;
            const auto term =
                math::pair(damping, norm, reference.radius, reference.ratio);
            sum.energy += pair.coefficient.value * term.energy;
            sum.edge(0, 1, delta,
                     2 * pair.coefficient.value * term.derivative[0],
                     pair.coefficient, term.energy);
        }
    }
    sum.flush(data, left, right);
}

/// D2 pair sum: one (left <= right) pair per block row, its translations
/// strided over `gridDim.x` blocks (QE `energy_london`, `force_london`,
/// `stres_london`).
__global__ void london_pairs(View data, const london::D2Pair* tables,
                             double cutoff2) {
    const int left = blockIdx.z, right = blockIdx.y;
    if (right < left)
        return;
    const auto pair = tables[data.sites[left].species * data.species
                             + data.sites[right].species];
    const auto offset =
        difference(data.sites[right].position, data.sites[left].position);
    const int begin = left == right ? data.images / 2 + 1 : 0;
    if (pair.c6 == 0 || begin + blockIdx.x * kThreads >= data.images)
        return;
    Sum<2> sum{};
    for (int item = begin + blockIdx.x * kThreads + threadIdx.x;
         item < data.images; item += gridDim.x * kThreads) {
        const auto shift = data.shifts[item];
        const double3 delta{offset.x + shift.x, offset.y + shift.y,
                            offset.z + shift.z};
        const double norm = squared(delta);
        if (norm > cutoff2)
            continue;
        if (norm == 0) {
            atomicExch(data.error, 1);
            continue;
        }
        const auto term = london::pair(pair, norm);
        sum.energy += term.energy;
        sum.edge(0, 1, delta, 2 * term.derivative, {}, 0);
    }
    sum.flush(data, left, right);
}

__global__ void triangles(View data) {
    const int left = blockIdx.z, right = blockIdx.y;
    if (right < left)
        return;
    const std::size_t first = key(left, right);
    const auto base = data.pairs[first];
    const double radius_left = table(data, left, right).radius;
    __shared__ Edge rows[kTile], columns[kTile];
    for (int last = right; last < data.count; ++last) {
        const std::size_t second = key(left, last);
        const auto alt = data.pairs[second],
                   closing = data.pairs[key(right, last)];
        const int stride = (alt.size + kTile - 1) / kTile;
        const auto tiles =
            std::size_t((base.size + kTile - 1) / kTile) * stride;
        if (blockIdx.x >= tiles)
            continue;
        const double radius_product = radius_left
                                      * table(data, left, last).radius
                                      * table(data, right, last).radius;
        const double factor =
            sqrt(base.coefficient.value * alt.coefficient.value
                 * closing.coefficient.value);
        Sum<3> sum{};
        for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
            const int row = (tile / stride) * kTile,
                      col = (tile % stride) * kTile;
            if (right == last && col < row)
                continue;
            if (threadIdx.x < kTile) {
                if (row + threadIdx.x < base.size)
                    rows[threadIdx.x] =
                        data.edges[first * data.capacity + row + threadIdx.x];
                if (col + threadIdx.x < alt.size)
                    columns[threadIdx.x] =
                        data.edges[second * data.capacity + col + threadIdx.x];
            }
            __syncthreads();
            const int across = threadIdx.x % kTile, down = threadIdx.x / kTile;
            if (row + down < base.size && col + across < alt.size
                && (right != last || row + down < col + across)) {
                const auto side = rows[down], next = columns[across];
                const auto delta = difference(next.delta, side.delta);
                const double norm = squared(delta);
                if (norm <= math::kCoordinationCutoff2 && norm > 0) {
                    const auto term = math::triangle(side.squared, next.squared,
                                                     norm, radius_product);
                    const double energy = factor * term.energy;
                    sum.energy += energy;
                    sum.edge(0, 1, side.delta, 2 * factor * term.derivative[0],
                             base.coefficient,
                             0.5 * energy / base.coefficient.value);
                    sum.edge(0, 2, next.delta, 2 * factor * term.derivative[1],
                             alt.coefficient,
                             0.5 * energy / alt.coefficient.value);
                    sum.edge(1, 2, delta, 2 * factor * term.derivative[2],
                             closing.coefficient,
                             0.5 * energy / closing.coefficient.value);
                }
            }
            __syncthreads();
        }
        sum.flush(data, left, right, last);
    }
}

/// Publish the term into a device frame. Each flag is independent. A
/// coincident-atom fault publishes nothing; `wait()` reports it.
__global__ void merge(View data, cuda::Frame target, bool forces, bool stress,
                      bool energy, double energy_scale, double force_scale) {
    const int atom = blockIdx.x * kThreads + threadIdx.x;
    if (*data.error)
        return;
    if (atom == 0 && energy)
        target.scalars->energy += data.output[0] * energy_scale;
    if (atom == 0 && stress)
        for (int lane = 0; lane < 6; ++lane)
            target.scalars->stress[lane] +=
                data.output[1 + lane] * energy_scale;
    if (forces && atom < data.count) {
        const auto force = data.output + 7 + 3 * atom;
        add_force(target.atoms.fx, atom, force[0] * force_scale,
                  target.force_fault);
        add_force(target.atoms.fy, atom, force[1] * force_scale,
                  target.force_fault);
        add_force(target.atoms.fz, atom, force[2] * force_scale,
                  target.force_fault);
    }
}

/// Grow-only device array (allocation only when a size grows).
template <class T>
struct DeviceArray {
    T* data = nullptr;
    std::size_t size = 0;
    void reserve(std::size_t n) {
        if (n <= size)
            return;
        if (data)
            ATV_CUDA_CHECK(cudaFree(data));
        data = nullptr;
        size = 0;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&data, n * sizeof(T)));
        size = n;
    }
    ~DeviceArray() {
        if (data)
            cudaFree(data);
    }
};

/// Grow-only pinned host array for asynchronous copies.
template <class T>
struct PinnedArray {
    T* data = nullptr;
    std::size_t size = 0;
    void reserve(std::size_t n) {
        if (n <= size)
            return;
        if (data)
            ATV_CUDA_CHECK(cudaFreeHost(data));
        data = nullptr;
        size = 0;
        ATV_CUDA_CHECK(cudaMallocHost(&data, n * sizeof(T)));
        size = n;
    }
    ~PinnedArray() {
        if (data)
            cudaFreeHost(data);
    }
};

} // namespace

struct PeriodicDispersion::Storage {
    cudaStream_t stream = nullptr;
    cudaEvent_t staged = nullptr;
    View view{};
    bool pending = false;
    DeviceArray<Site> sites;
    DeviceArray<double3> shifts;
    DeviceArray<math::D3Pair> tables;
    DeviceArray<london::D2Pair> london_tables;
    DeviceArray<PairState> pairs;
    DeviceArray<Edge> edges;
    DeviceArray<double> slope, cn, lambda, output;
    DeviceArray<int> error;
    PinnedArray<Site> site_stage;
    PinnedArray<double3> shift_stage;
    PinnedArray<math::D3Pair> table_stage;
    PinnedArray<london::D2Pair> london_stage;
    PinnedArray<double> host;
    PinnedArray<int> host_error;
    ~Storage() {
        if (staged)
            cudaEventDestroy(staged);
    }
};

PeriodicDispersion::PeriodicDispersion()
    : storage_(std::make_unique<Storage>()) {
    ATV_CUDA_CHECK(
        cudaEventCreateWithFlags(&storage_->staged, cudaEventDisableTiming));
    storage_->host_error.reserve(1);
}

PeriodicDispersion::~PeriodicDispersion() = default;

void PeriodicDispersion::enqueue(const cpu::Frame& frame,
                                 const ATV::pw::Dispersion& model,
                                 cudaStream_t stream) {
    auto& s = *storage_;
    const auto* d3 = std::get_if<ATV::pw::D3>(&model);
    const auto* d2 = std::get_if<ATV::pw::D2>(&model);
    if (!d3 && !d2)
        throw std::logic_error("PW dispersion: enqueue without a model");
    // Error path only: an exception between enqueue and wait left a copy in
    // flight; it must land before the staging buffers are rewritten.
    if (s.pending) {
        ATV_CUDA_CHECK(cudaEventSynchronize(s.staged));
        s.pending = false;
    }
    const int count = frame.nlocal();
    if (count <= 0 || count > 46340)
        throw std::invalid_argument("PW dispersion requires between 1 and "
                                    "46340 atoms in a periodic cell");
    // Host tables first: they validate the species before any allocation.
    std::optional<cpu::pw::internal::D3Species> d3_species;
    std::optional<cpu::pw::internal::D2Species> d2_species;
    if (d3)
        d3_species.emplace(frame);
    else
        d2_species.emplace(frame, *d2);
    const auto& site_species = d3 ? d3_species->species : d2_species->species;
    const int species_count = d3 ? d3_species->count : d2_species->count;
    const cpu::pw::internal::DispersionGeometry geometry =
        d3 ? cpu::pw::internal::DispersionGeometry(
                 frame, std::sqrt(math::kPairCutoff2),
                 math::kCoordinationCutoff)
           : cpu::pw::internal::DispersionGeometry(frame, d2->cutoff_bohr, 0);
    const int images = int(geometry.shifts.size());
    const int capacity = geometry.capacity;
    const std::size_t pair_count = key(0, count);
    const std::size_t edge_count = d3 ? pair_count * capacity : 0;
    if (edge_count > s.edges.size) {
        std::size_t free = 0, total = 0;
        ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::size_t bytes = edge_count * (sizeof(Edge) + sizeof(double));
        if (bytes > free)
            throw std::length_error(
                "PW D3: the coordination edges of " + std::to_string(count)
                + " atoms need " + std::to_string(bytes >> 20)
                + " MiB of device memory, " + std::to_string(free >> 20)
                + " MiB are free; use the CPU PW or a larger cell");
    }
    const std::size_t table_count = std::size_t(species_count) * species_count;
    const std::size_t outputs = 7 + 3 * std::size_t(count);
    s.sites.reserve(count);
    s.shifts.reserve(images);
    s.cn.reserve(count);
    s.lambda.reserve(count);
    s.output.reserve(outputs);
    s.error.reserve(1);
    s.site_stage.reserve(count);
    s.shift_stage.reserve(images);
    s.host.reserve(outputs);
    if (d3) {
        s.tables.reserve(table_count);
        s.pairs.reserve(pair_count);
        s.edges.reserve(edge_count);
        s.slope.reserve(edge_count);
        s.table_stage.reserve(table_count);
    } else {
        s.london_tables.reserve(table_count);
        s.london_stage.reserve(table_count);
    }

    for (int atom = 0; atom < count; ++atom) {
        const auto& r = geometry.positions[atom];
        s.site_stage.data[atom] = {{r[0], r[1], r[2]}, site_species[atom]};
    }
    for (int image = 0; image < images; ++image) {
        const auto& t = geometry.shifts[image];
        s.shift_stage.data[image] = {t[0], t[1], t[2]};
    }
    s.stream = stream;
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.sites.data, s.site_stage.data,
                                   count * sizeof(Site), cudaMemcpyHostToDevice,
                                   stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.shifts.data, s.shift_stage.data,
                                   images * sizeof(double3),
                                   cudaMemcpyHostToDevice, stream));
    if (d3) {
        std::memcpy(s.table_stage.data, d3_species->pairs.data(),
                    table_count * sizeof(math::D3Pair));
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.tables.data, s.table_stage.data,
                                       table_count * sizeof(math::D3Pair),
                                       cudaMemcpyHostToDevice, stream));
    } else {
        std::memcpy(s.london_stage.data, d2_species->pairs.data(),
                    table_count * sizeof(london::D2Pair));
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.london_tables.data,
                                       s.london_stage.data,
                                       table_count * sizeof(london::D2Pair),
                                       cudaMemcpyHostToDevice, stream));
    }
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.cn.data, 0, count * sizeof(double), stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.lambda.data, 0, count * sizeof(double), stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.output.data, 0, outputs * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.error.data, 0, sizeof(int), stream));

    const View data =
        s.view = {count,         images,        capacity,      species_count,
                  s.sites.data,  s.shifts.data, s.tables.data, s.pairs.data,
                  s.edges.data,  s.slope.data,  s.cn.data,     s.lambda.data,
                  s.output.data, s.error.data};
    const dim3 pair_grid((images + kThreads - 1) / kThreads, count, count);
    if (d2) {
        london_pairs<<<pair_grid, kThreads, 0, stream>>>(
            data, s.london_tables.data, d2->cutoff_bohr * d2->cutoff_bohr);
    } else {
        const auto& short_grid = geometry.coordination_extent;
        const auto& long_grid = geometry.pair_extent;
        compact<<<dim3(count, count), kThreads, 0, stream>>>(
            data, {short_grid[0], short_grid[1], short_grid[2]},
            {long_grid[0], long_grid[1], long_grid[2]});
        interpolate<<<(count * count + kThreads - 1) / kThreads, kThreads, 0,
                      stream>>>(data);
        pairs<false><<<pair_grid, kThreads, 0, stream>>>(data, d3->damping);
        if (d3->three_body)
            triangles<<<dim3(kTriangleBlocks, count, count), kThreads, 0,
                        stream>>>(data);
        pairs<true><<<dim3((capacity + kThreads - 1) / kThreads, count, count),
                      kThreads, 0, stream>>>(data, d3->damping);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.host.data, s.output.data,
                                   outputs * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.host_error.data, s.error.data, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaEventRecord(s.staged, stream));
    s.pending = true;
}

void PeriodicDispersion::publish(cuda::Frame& target, bool forces, bool stress,
                                 bool energy) {
    const auto& s = *storage_;
    if (!s.pending)
        throw std::logic_error("PW dispersion: publish without enqueue");
    merge<<<(s.view.count + kThreads - 1) / kThreads, kThreads, 0, s.stream>>>(
        s.view, target, forces, stress, energy, units::kHartreeInEv,
        units::kHartreePerBohrInEvPerAngstrom);
    ATV_CUDA_CHECK(cudaGetLastError());
}

std::span<const double> PeriodicDispersion::wait() {
    auto& s = *storage_;
    if (!s.pending)
        throw std::logic_error("PW dispersion: wait without enqueue");
    ATV_CUDA_CHECK(cudaEventSynchronize(s.staged));
    s.pending = false;
    if (*s.host_error.data)
        throw std::invalid_argument("PW dispersion: coincident atoms");
    return {s.host.data, 7 + 3 * std::size_t(s.view.count)};
}

} // namespace ATV::cuda::pw::internal
