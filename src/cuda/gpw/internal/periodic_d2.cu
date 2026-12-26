/// @file cuda/gpw/internal/periodic_d2.cu
/// @brief Periodic image tiles for CP2K calculate_dispersion_d2_pairpot.
#include "atomiverse/cuda/gpw/internal/periodic_d2.cuh"

#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include <algorithm>
#include <cmath>

namespace ATV::cuda::gpw::internal {
namespace {
namespace london = ATV::pw::internal::d2;
constexpr int threads = 128;

using Image = cpu::gpw::internal::D2Images::Image;
struct Site {
    double3 position;
    int species;
    int2 range;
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

__global__ void centers(const Site* sites, const Image* rows,
                        const double3* shifts, const int* neighbors,
                        int species, const london::D2Pair* pairs,
                        double cutoff2, double* result) {
    const int i = blockIdx.x;
    const Site left = sites[i];
    const auto r = left.position;
    Sum sum{};
    for (int k = threadIdx.x; k < left.range.y; k += threads) {
        const int index = neighbors[left.range.x + k];
        if (index <= i)
            continue;
        const auto image = rows[index];
        const Site right = sites[image.atom];
        const auto t = shifts[image.shift];
        const auto q = right.position;
        const double d[] = {(q.x - r.x) + t.x, (q.y - r.y) + t.y,
                            (q.z - r.z) + t.z};
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 <= 1e-6 || r2 > cutoff2)
            continue;
        const auto p =
            london::pair(pairs[left.species * species + right.species], r2);
        sum.energy += p.energy;
        const double g = 2 * p.derivative;
        for (int a = 0; a < 3; ++a) {
            const double f = g * d[a];
            if (image.atom != i) {
                sum.force[a] += f;
                atomicAdd(result + 7 + 3 * image.atom + a, -f);
            }
            sum.virial[a] -= f * d[a];
        }
        sum.virial[3] -= g * d[0] * d[1];
        sum.virial[4] -= g * d[0] * d[2];
        sum.virial[5] -= g * d[1] * d[2];
    }
    __shared__ Reduce::TempStorage temp;
    const Sum total = Reduce(temp).Sum(sum);
    if (!threadIdx.x) {
        atomicAdd(result, total.energy);
        for (int a = 0; a < 6; ++a)
            atomicAdd(result + 1 + a, total.virial[a]);
        for (int a = 0; a < 3; ++a)
            atomicAdd(result + 7 + 3 * i + a, total.force[a]);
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
    Buffer<Site> sites;
    Buffer<Image> rows;
    Buffer<double3> shifts;
    Buffer<int> neighbors;
    Buffer<london::D2Pair> pairs;
    Buffer<double> result;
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
    if (!list.total_pairs)
        return;
    // Transfer the padded CSR directly. Each positive image contributes
    // once, with the exact cutoff and both endpoint forces evaluated together.
    s.sites.allocate(n);
    s.rows.allocate(images.rows.size());
    s.shifts.allocate(images.geometry.shifts.size());
    s.neighbors.allocate(list.total_pairs);
    s.pairs.allocate(table.pairs.size());
    const size_t size = 7 + 3ULL * n;
    s.result.allocate(size);
    for (int i = 0; i < n; ++i) {
        const auto& r = images.geometry.positions[i];
        s.sites.host[i] = {{r[0], r[1], r[2]},
                           table.species[i],
                           {list.firstneigh[i], list.numneigh[i]}};
    }
    std::transform(images.geometry.shifts.begin(), images.geometry.shifts.end(),
                   s.shifts.host, [](const auto& t) {
                       return make_double3(t[0], t[1], t[2]);
                   });
    std::copy(images.rows.begin(), images.rows.end(), s.rows.host);
    std::copy_n(list.neighbors.begin(), list.total_pairs, s.neighbors.host);
    std::copy(table.pairs.begin(), table.pairs.end(), s.pairs.host);
    s.sites.upload(n, stream);
    s.rows.upload(images.rows.size(), stream);
    s.shifts.upload(images.geometry.shifts.size(), stream);
    s.neighbors.upload(list.total_pairs, stream);
    s.pairs.upload(table.pairs.size(), stream);
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.result.device, 0, size * sizeof(double), stream));
    centers<<<n, threads, 0, stream>>>(
        s.sites.device, s.rows.device, s.shifts.device, s.neighbors.device,
        table.count, s.pairs.device, model.cutoff_bohr * model.cutoff_bohr,
        s.result.device);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(s.result.host, s.result.device,
                                   size * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
}

cpu::pw::internal::DispersionTerm PeriodicD2::retrieve() const {
    const auto& s = *storage_;
    cpu::pw::internal::DispersionTerm term;
    term.forces_ha_bohr.resize(s.n);
    if (!s.result.device)
        return term;
    ATV_CUDA_CHECK(cudaStreamSynchronize(s.stream));
    const auto* out = s.result.host;
    if (!std::all_of(out, out + 7 + 3ULL * s.n,
                     [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("GPW D2: nonfinite energy, force or virial");
    term.energy_ha = out[0];
    std::copy_n(out + 1, 6, term.virial_ha.begin());
    for (int i = 0; i < s.n; ++i)
        std::copy_n(out + 7 + 3 * i, 3, term.forces_ha_bohr[i].begin());
    return term;
}
} // namespace ATV::cuda::gpw::internal
