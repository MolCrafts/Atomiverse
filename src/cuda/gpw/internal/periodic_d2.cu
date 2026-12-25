/// @file cuda/gpw/internal/periodic_d2.cu
/// @brief Directed image tiles for CP2K calculate_dispersion_d2_pairpot.
#include "atomiverse/cuda/gpw/internal/periodic_d2.cuh"

#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include <algorithm>
#include <limits>

namespace ATV::cuda::gpw::internal {
namespace {
namespace london = ATV::pw::internal::d2;
constexpr int threads = 128;

struct Edge {
    double x, y, z; // Wrapped displacement plus explicit translation [Bohr].
    int owner, parameter;
};

struct Sum {
    double energy, virial[6], force[3];
    __device__ Sum operator+(const Sum& other) const {
        Sum s = *this;
        s.energy += other.energy;
        for (int a = 0; a < 6; ++a)
            s.virial[a] += other.virial[a];
        for (int a = 0; a < 3; ++a)
            s.force[a] += other.force[a];
        return s;
    }
};
using Reduce = cub::BlockReduce<Sum, threads>;

__global__ void centers(const int2* ranges, const Edge* edges,
                        const london::D2Pair* pairs, Sum* partial,
                        double* forces) {
    const int i = blockIdx.x;
    const auto range = ranges[i];
    Sum sum{};
    for (int k = threadIdx.x; k < range.y; k += threads) {
        const Edge e = edges[range.x + k];
        const double d[] = {e.x, e.y, e.z};
        const auto p =
            london::pair(pairs[e.parameter], e.x * e.x + e.y * e.y + e.z * e.z);
        sum.energy += 0.5 * p.energy;
        for (int a = 0; a < 3; ++a) {
            const double f = p.derivative * d[a];
            if (e.owner != i)
                sum.force[a] += 2 * f;
            sum.virial[a] -= f * d[a];
        }
        sum.virial[3] -= p.derivative * e.x * e.y;
        sum.virial[4] -= p.derivative * e.x * e.z;
        sum.virial[5] -= p.derivative * e.y * e.z;
    }
    __shared__ Reduce::TempStorage temp;
    const Sum total = Reduce(temp).Sum(sum);
    if (!threadIdx.x) {
        partial[i] = total;
        for (int a = 0; a < 3; ++a)
            forces[3 * i + a] = total.force[a];
    }
}

__global__ void totals(const Sum* partial, int n, double* result) {
    Sum sum{};
    // Reuse the otherwise discarded force lanes to propagate a nonfinite
    // center force through the reduction without racing on a global flag.
    for (int i = threadIdx.x; i < n; i += threads) {
        Sum next = partial[i];
        for (int a = 0; a < 3; ++a)
            next.force[a] = isfinite(next.force[a]) ? 0.0 : 1.0;
        sum = sum + next;
    }
    __shared__ Reduce::TempStorage temp;
    const Sum total = Reduce(temp).Sum(sum);
    if (!threadIdx.x) {
        bool fault = !isfinite(total.energy);
        for (int a = 0; a < 3; ++a)
            fault |= total.force[a] != 0;
        for (int a = 0; a < 6; ++a)
            fault |= !isfinite(total.virial[a]);
        result[7] = fault;
        result[0] = total.energy;
        for (int a = 0; a < 6; ++a)
            result[1 + a] = total.virial[a];
    }
}

template <class T>
struct Buffer {
    T* host = nullptr;
    T* device = nullptr;
    void allocate(size_t n) {
        ATV_CUDA_CHECK(device_malloc(&device, n * sizeof(T)));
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
    Buffer<Edge> edges;
    Buffer<int2> ranges;
    Buffer<london::D2Pair> pairs;
    Buffer<double> result;
    Sum* partial = nullptr;
    ~Storage() {
        if (partial)
            cudaFree(partial);
    }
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

    const cpu::gpw::internal::D2Images images(frame, model.cutoff_bohr);
    const auto& list = images.list;
    const auto& pos = images.geometry.positions;
    const double cutoff2 = model.cutoff_bohr * model.cutoff_bohr;
    // Count and pack both directions from one cutoff decision. In
    // particular, a self image exactly on the cell face needs both signs.
    auto visit = [&](auto emit) {
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < list.numneigh[i]; ++k) {
                const int index = list.neighbors[list.firstneigh[i] + k];
                if (index <= i)
                    continue;
                const auto [j, shift] = images.rows[index];
                const auto d =
                    (pos[j] - pos[i]) + images.geometry.shifts[shift];
                const double r2 = d.norm_squared();
                if (r2 > 1e-6 && r2 <= cutoff2)
                    emit(i, j, d);
            }
        }
    };
    if (list.total_pairs > std::numeric_limits<int>::max() / 2)
        throw std::length_error("GPW D2: too many directed edges");
    s.ranges.allocate(n);
    std::fill_n(s.ranges.host, n, make_int2(0, 0));
    visit([&](int i, int j, const auto&) {
        ++s.ranges.host[i].y;
        ++s.ranges.host[j].y;
    });
    int count = 0;
    for (int i = 0; i < n; ++i) {
        auto& range = s.ranges.host[i];
        range.x = count;
        count += range.y;
        range.y = 0;
    }
    if (!count)
        return;
    s.edges.allocate(count);
    visit([&](int i, int j, const auto& d) {
        const int parameter = table.species[i] * table.count + table.species[j];
        auto& left = s.ranges.host[i];
        auto& right = s.ranges.host[j];
        s.edges.host[left.x + left.y++] = {d[0], d[1], d[2], j, parameter};
        s.edges.host[right.x + right.y++] = {-d[0], -d[1], -d[2], i, parameter};
    });
    s.pairs.allocate(table.pairs.size());
    std::copy(table.pairs.begin(), table.pairs.end(), s.pairs.host);
    const size_t size = 8 + 3ULL * n;
    s.result.allocate(size);
    ATV_CUDA_CHECK(device_malloc(&s.partial, n * sizeof(Sum)));
    s.pairs.upload(table.pairs.size(), stream);
    s.edges.upload(count, stream);
    s.ranges.upload(n, stream);
    centers<<<n, threads, 0, stream>>>(s.ranges.device, s.edges.device,
                                       s.pairs.device, s.partial,
                                       s.result.device + 8);
    ATV_CUDA_CHECK(cudaGetLastError());
    totals<<<1, threads, 0, stream>>>(s.partial, n, s.result.device);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.result.host, s.result.device,
                                   size * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
}

cpu::pw::internal::DispersionTerm PeriodicD2::retrieve() const {
    const auto& s = *storage_;
    cpu::pw::internal::DispersionTerm term;
    term.forces_ha_bohr.resize(s.n);
    if (!s.partial)
        return term;
    ATV_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    const auto* out = s.result.host;
    if (out[7])
        throw std::runtime_error("GPW D2: nonfinite energy, force or virial");
    term.energy_ha = out[0];
    std::copy_n(out + 1, 6, term.virial_ha.begin());
    for (int i = 0; i < s.n; ++i)
        std::copy_n(out + 8 + 3 * i, 3, term.forces_ha_bohr[i].begin());
    return term;
}
} // namespace ATV::cuda::gpw::internal
