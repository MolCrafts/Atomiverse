#include "atomiverse/cuda/potentials/internal/harmonic_endpoint_work.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include <thrust/device_vector.h>

namespace ATV::cuda::internal {
namespace {
struct Bond {
    int i, j, type;
};
struct Spring {
    double k, rest;
};

__global__ void endpoint_energies(const Bond* bonds, int count,
                                  const Spring* springs, int na, int terms,
                                  const StorageReal* xyz, int n, Box box,
                                  double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<double, 2> energy{};
    if (idx < count) {
        const auto [i, j, type] = bonds[idx];
        double dx = xyz[i] - xyz[j];
        double dy = xyz[n + i] - xyz[n + j];
        double dz = xyz[2 * n + i] - xyz[2 * n + j];
        box.min_image(dx, dy, dz);
        const double rr = dx * dx + dy * dy + dz * dz;
        double r = -1;
        for (int s = 0; s < terms; ++s) {
            const auto [k, rest] = springs[type * terms + s];
            if (rest == 0)
                energy[s >= na] += k * rr;
            else {
                if (r < 0)
                    r = sqrt(rr);
                const double dr = r - rest;
                energy[s >= na] += k * dr * dr;
            }
        }
    }
    using Sum = cub::BlockReduce<::cuda::std::array<double, 2>, kDefaultBlock>;
    __shared__ typename Sum::TempStorage scratch;
    const auto pair = Sum(scratch).Reduce(energy, SumComponents<double, 2>{});
    if (threadIdx.x == 0) {
        atomicAdd(result, pair[0]);
        atomicAdd(result + 1, pair[1]);
    }
}
} // namespace

struct HarmonicEndpointWork::State {
    thrust::device_vector<Bond> bonds;
    thrust::device_vector<Spring> springs;
    thrust::device_vector<StorageReal> xyz;
    thrust::device_vector<double> energy;
};

HarmonicEndpointWork::HarmonicEndpointWork() = default;
HarmonicEndpointWork::~HarmonicEndpointWork() = default;

std::array<double, 2>
HarmonicEndpointWork::run(const cpu::Frame& frame,
                          const std::vector<cpu::task::BondHarmonicParams>& a,
                          const std::vector<cpu::task::BondHarmonicParams>& b) {
    const int n = frame.nlocal();
    if (!frame.has_bonded())
        return {};
    if (!state_) {
        const auto& rows = frame.meta.get(cpu::kTagIndex);
        const auto counts = frame.span(kAtom_num_bond);
        const auto partners = frame.span(kAtom_bond_atom);
        const auto types = frame.span(kAtom_bond_type);
        std::vector<Bond> bonds;
        int highest = -1;
        for (int i = 0; i < n; ++i)
            for (int m = 0; m < counts[i]; ++m) {
                const int t = types(i, m);
                if (t < 0)
                    throw std::invalid_argument("negative bond type");
                highest = std::max(highest, t);
                bonds.push_back({i, rows.at(partners(i, m)), t});
            }
        if (bonds.empty())
            return {};
        std::vector<Spring> springs;
        for (auto endpoint : {&a, &b})
            for (const auto& p : *endpoint)
                if (p.K.size() <= size_t(highest) || p.K.size() != p.r0.size())
                    throw std::invalid_argument(
                        "BondHarmonic needs K and r0 for every raw bond type");
        for (int t = 0; t <= highest; ++t)
            for (auto endpoint : {&a, &b})
                for (const auto& p : *endpoint)
                    springs.push_back({p.K[t], p.r0[t]});
        auto state = std::make_unique<State>();
        state->bonds = bonds;
        state->springs = springs;
        state->xyz.resize(3 * n);
        state->energy.resize(2);
        state_ = std::move(state);
    }
    auto& d = *state_;
    auto* xyz = thrust::raw_pointer_cast(d.xyz.data());
    auto* energy = thrust::raw_pointer_cast(d.energy.data());
    geom_t cell[9];
    for (int k = 0; k < 9; ++k)
        cell[k] = frame.box.cell()(k / 3, k % 3);
    Box box;
    box.assign_cell(cell);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(xyz, frame.span(key).data(),
                                       n * sizeof(StorageReal),
                                       cudaMemcpyHostToDevice));
        xyz += n;
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(energy, 0, 2 * sizeof(double)));
    endpoint_energies<<<grid_size(d.bonds.size()), kDefaultBlock>>>(
        thrust::raw_pointer_cast(d.bonds.data()), d.bonds.size(),
        thrust::raw_pointer_cast(d.springs.data()), a.size(),
        a.size() + b.size(), thrust::raw_pointer_cast(d.xyz.data()), n, box,
        energy);
    ATV_CUDA_CHECK(cudaGetLastError());
    // A public snapshot is one complete run. Retrieve only its two scalars.
    std::array<double, 2> result;
    ATV_CUDA_CHECK(cudaMemcpy(result.data(), energy, sizeof(result),
                              cudaMemcpyDeviceToHost));
    return result;
}
} // namespace ATV::cuda::internal
