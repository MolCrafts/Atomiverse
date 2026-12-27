/// @file cuda/gpw/internal/periodic_d2.cu
/// @brief Periodic image tiles for CP2K calculate_dispersion_d2_pairpot.
#include "atomiverse/cuda/gpw/internal/periodic_d2.cuh"

#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/compat/cub/device/device_reduce.cuh"
#include "atomiverse/cuda/device/compat/cub/device/device_scan.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ATV::cuda::gpw::internal {
namespace {
namespace london = ATV::pw::internal::d2;
constexpr int threads = 128;

struct Site {
    double3 position;
    int species;
};

struct Grid {
    int nx, ny, nz;
    double width;

    __device__ int index(int x, int y, int z) const {
        return (z * ny + y) * nx + x;
    }

    __device__ int bin(double3 p) const {
        return index(min(nx - 1, max(0, int(p.x / width))),
                     min(ny - 1, max(0, int(p.y / width))),
                     min(nz - 1, max(0, int(p.z / width))));
    }
};

__global__ void histogram(Grid grid, const Site* sites, int n, int* counts,
                          int* ranks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        ranks[i] = atomicAdd(counts + grid.bin(sites[i].position), 1);
}

__global__ void scatter(Grid grid, const Site* sites, int n, const int* offsets,
                        const int* ranks, int* order) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        order[offsets[grid.bin(sites[i].position)] + ranks[i]] = i;
}

struct Totals {
    double energy, virial[6];
    bool invalid;
};

struct Combine {
    __host__ __device__ Totals operator()(Totals a, const Totals& b) const {
        a.energy += b.energy;
        for (int k = 0; k < 6; ++k)
            a.virial[k] += b.virial[k];
        a.invalid |= b.invalid;
        return a;
    }
};

struct Sum {
    Totals totals;
    double force[3];
    __device__ Sum operator+(const Sum& other) const {
        Sum s = *this;
        s.totals = Combine{}(totals, other.totals);
        for (int a = 0; a < 3; ++a)
            s.force[a] += other.force[a];
        return s;
    }
};
using Reduce = cub::BlockReduce<Sum, threads>;

// Query r_i - T in the primary bins instead of replicating all sites at
// every translation T. Each strip covers at most three adjacent x bins.
__global__ void centers(const Site* sites, int n, Grid grid, const int* offsets,
                        const double3* shifts, const int* order, int tiles,
                        int species, const london::D2Pair* pairs,
                        double cutoff2, Totals* partial, double* forces) {
    const int tile = blockIdx.x % tiles;
    const int row = blockIdx.x / tiles;
    const int i = row % n;
    const int shift = row / n;
    const Site left = sites[i];
    const auto r = left.position;
    const auto t = shifts[shift];
    const int x = int(floor((r.x - t.x) / grid.width));
    const int y = int(floor((r.y - t.y) / grid.width));
    const int z = int(floor((r.z - t.z) / grid.width));
    if (x < -1 || x > grid.nx || y < -1 || y > grid.ny || z < -1
        || z > grid.nz) {
        if (!threadIdx.x)
            partial[blockIdx.x] = {};
        return;
    }
    Sum sum{};
    for (int iz = max(0, z - 1); iz <= min(grid.nz - 1, z + 1); ++iz)
        for (int iy = max(0, y - 1); iy <= min(grid.ny - 1, y + 1); ++iy) {
            const int begin = offsets[grid.index(max(0, x - 1), iy, iz)];
            const int end = offsets[grid.index(min(grid.nx, x + 2), iy, iz)];
            for (long k = long(begin) + tile * threads + threadIdx.x; k < end;
                 k += long(tiles) * threads) {
                const int j = order[k];
                if (!shift && j <= i)
                    continue;
                const Site right = sites[j];
                const auto q = right.position;
                const double d[] = {(q.x - r.x) + t.x, (q.y - r.y) + t.y,
                                    (q.z - r.z) + t.z};
                const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if (r2 <= 1e-6 || r2 > cutoff2)
                    continue;
                const auto p = london::pair(
                    pairs[left.species * species + right.species], r2);
                if (!isfinite(p.energy) || !isfinite(p.derivative)) {
                    sum.totals.invalid = true;
                    continue;
                }
                sum.totals.energy += p.energy;
                const double g = 2 * p.derivative;
                for (int a = 0; a < 3; ++a) {
                    const double f = g * d[a];
                    if (j != i) {
                        sum.force[a] += f;
                        atomicAdd(forces + 3ULL * j + a, -f);
                    }
                    sum.totals.virial[a] -= f * d[a];
                }
                sum.totals.virial[3] -= g * d[0] * d[1];
                sum.totals.virial[4] -= g * d[0] * d[2];
                sum.totals.virial[5] -= g * d[1] * d[2];
            }
        }
    __shared__ Reduce::TempStorage temp;
    const Sum total = Reduce(temp).Sum(sum);
    if (!threadIdx.x) {
        partial[blockIdx.x] = total.totals;
        for (int a = 0; a < 3; ++a)
            atomicAdd(forces + 3ULL * i + a, total.force[a]);
    }
}

template <class T>
struct Buffer {
    T* host = nullptr;
    T* device = nullptr;
    void allocate(size_t n, bool pinned = true) {
        ATV_CUDA_CHECK(device_malloc(&device, n * sizeof(T)));
        if (pinned)
            ATV_CUDA_CHECK(
                cudaMallocHost(reinterpret_cast<void**>(&host), n * sizeof(T)));
    }
    void upload(size_t n, cudaStream_t stream) {
        if (n)
            ATV_CUDA_CHECK(cudaMemcpyAsync(device, host, n * sizeof(T),
                                           cudaMemcpyHostToDevice, stream));
    }
    ~Buffer() {
        if (device)
            cudaFree(device);
        if (host)
            cudaFreeHost(host);
    }
};
} // namespace

struct PeriodicD2::Storage {
    cudaStream_t stream;
    int n;
    Buffer<Site> sites;
    Buffer<int> bins;
    Buffer<unsigned char> scratch;
    Buffer<double3> shifts;

    Buffer<london::D2Pair> pairs;
    Buffer<Totals> partial, result;
    Buffer<double> forces;
};

PeriodicD2::~PeriodicD2() = default;

PeriodicD2::PeriodicD2(const cpu::Frame& frame, const ATV::pw::D2& model,
                       cudaStream_t stream)
    : storage_(std::make_unique<Storage>()) {
    auto& s = *storage_;
    s.stream = stream;
    const int n = s.n = frame.nlocal();
    const cpu::pw::internal::D2Species table(frame, model);
    if (!n || !model.scale || model.cutoff_bohr <= 0.001)
        return;

    const cpu::pw::internal::DispersionGeometry geometry(frame,
                                                         model.cutoff_bohr, 0);
    const auto lengths =
        frame.box.to_cartesian({1, 1, 1}) * units::kAngstromInBohr;
    const double extent =
        std::max({lengths[0], lengths[1], lengths[2], model.cutoff_bohr});
    // Bound the histogram even in a dilute cell. Pad the inclusive cutoff
    // against rounding when the shifted center falls on a bin face.
    const double width =
        std::max(model.cutoff_bohr
                     + 16 * std::numeric_limits<double>::epsilon() * extent,
                 extent / std::cbrt(8.0 * n));
    Grid grid{int(lengths[0] / width) + 1, int(lengths[1] / width) + 1,
              int(lengths[2] / width) + 1, width};
    const long bins = long(grid.nx) * grid.ny * grid.nz;
    const size_t shifts = geometry.shifts.size() / 2 + 1;
    const int tiles = 1 + (n - 1) / bins / threads;
    if (bins >= std::numeric_limits<int>::max()
        || shifts > size_t(std::numeric_limits<int>::max()) / n / tiles)
        throw std::length_error("GPW D2: too many bins or image tiles");

    s.sites.allocate(n);
    s.shifts.allocate(shifts);
    s.bins.allocate(2 * (bins + 1) + 2ULL * n, false);
    auto* counts = s.bins.device;
    auto* offsets = counts + bins + 1;
    auto* ranks = offsets + bins + 1;
    auto* order = ranks + n;
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes, counts, offsets, int(bins + 1), stream));

    s.pairs.allocate(table.pairs.size());
    const size_t size = 3ULL * n;
    const int work = n * shifts * tiles;
    s.partial.allocate(work, false);
    s.result.allocate(1);
    s.forces.allocate(size);
    // Scan and reduction use the same stream and can share scratch.
    size_t reduce_bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
        nullptr, reduce_bytes, s.partial.device, s.result.device, work,
        Combine{}, Totals{}, stream));
    s.scratch.allocate(std::max(bytes, reduce_bytes), false);
    for (int i = 0; i < n; ++i) {
        const auto& r = geometry.positions[i];
        s.sites.host[i] = {{r[0], r[1], r[2]}, table.species[i]};
    }
    std::transform(
        geometry.shifts.end() - shifts, geometry.shifts.end(), s.shifts.host,
        [](const auto& t) { return make_double3(t[0], t[1], t[2]); });
    std::copy(table.pairs.begin(), table.pairs.end(), s.pairs.host);
    s.sites.upload(n, stream);
    s.shifts.upload(shifts, stream);
    s.pairs.upload(table.pairs.size(), stream);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(counts, 0, (bins + 1) * sizeof(int), stream));
    const int blocks = 1 + (n - 1) / threads;
    histogram<<<blocks, threads, 0, stream>>>(grid, s.sites.device, n, counts,
                                              ranks);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        s.scratch.device, bytes, counts, offsets, int(bins + 1), stream));
    scatter<<<blocks, threads, 0, stream>>>(grid, s.sites.device, n, offsets,
                                            ranks, order);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.forces.device, 0, size * sizeof(double), stream));
    centers<<<work, threads, 0, stream>>>(
        s.sites.device, n, grid, offsets, s.shifts.device, order, tiles,
        table.count, s.pairs.device, model.cutoff_bohr * model.cutoff_bohr,
        s.partial.device, s.forces.device);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
        s.scratch.device, reduce_bytes, s.partial.device, s.result.device, work,
        Combine{}, Totals{}, stream));
}

cpu::pw::internal::DispersionTerm PeriodicD2::retrieve() const {
    const auto& s = *storage_;
    cpu::pw::internal::DispersionTerm term;
    term.forces_ha_bohr.resize(s.n);
    if (!s.result.device)
        return term;
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.result.host, s.result.device,
                                   sizeof(Totals), cudaMemcpyDeviceToHost,
                                   s.stream));
    const auto count = 3ULL * s.n;
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.forces.host, s.forces.device,
                                   count * sizeof(double),
                                   cudaMemcpyDeviceToHost, s.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    const auto& out = *s.result.host;
    const auto finite = [](double x) { return std::isfinite(x); };
    if (out.invalid || !finite(out.energy)
        || !std::all_of(out.virial, out.virial + 6, finite)
        || !std::all_of(s.forces.host, s.forces.host + count, finite))
        throw std::runtime_error("GPW D2: nonfinite energy, force or virial");
    term.energy_ha = out.energy;
    std::copy_n(out.virial, 6, term.virial_ha.begin());
    for (int i = 0; i < s.n; ++i)
        std::copy_n(s.forces.host + 3ULL * i, 3,
                    term.forces_ha_bohr[i].begin());
    return term;
}
} // namespace ATV::cuda::gpw::internal
