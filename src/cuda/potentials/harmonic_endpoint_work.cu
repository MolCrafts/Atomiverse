#include "atomiverse/cuda/potentials/internal/harmonic_endpoint_work.cuh"

#include "atomiverse/cpu/frame/internal/minimum_image.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include <algorithm>
#include <cmath>
#include <thrust/device_vector.h>
#include <type_traits>

namespace ATV::cuda::internal
{
namespace
{
struct ReducedCell
{
    double q[9], r[9];

    __device__ double distance_squared(double dx, double dy, double dz) const
    {
        // Orthogonal Q preserves lengths. For each z,y pair the nearest x
        // is exact by rounding in the upper triangular system.
        const double x = q[0] * dx + q[3] * dy + q[6] * dz;
        const double y = q[1] * dx + q[4] * dy + q[7] * dz;
        const double z = q[2] * dx + q[5] * dy + q[8] * dz;
        // mic_reduce guarantees Rii^2 <= 2 R(i+1,i+1)^2. Nearest-plane
        // rounding therefore costs at most 7/4 Rzz^2, and at fixed z
        // at most 3/4 Ryy^2 in x,y. Offsets beyond +/-1 cost >= 9/4.
        double best = INFINITY;
        for (int k = -1; k <= 1; ++k)
        {
            const double nz = nearbyint(z / r[8]) + k;
            const double rz = z - nz * r[8];
            const double ty = y - nz * r[5];
            for (int j = -1; j <= 1; ++j)
            {
                const double ny = nearbyint(ty / r[4]) + j;
                const double ry = ty - ny * r[4];
                const double tx = x - nz * r[2] - ny * r[1];
                const double rx = tx - nearbyint(tx / r[0]) * r[0];
                best = fmin(best, rx * rx + ry * ry + rz * rz);
            }
        }
        return best;
    }
};

template <class Cell>
__global__ void endpoint_energies(const int* bonds, int count, const double* coefficients, int ntypes, int na,
                                  int terms, const StorageReal* xyz, int n, Cell box, double* result)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<double, 2> energy{};
    if (idx < count)
    {
        const int i = bonds[idx];
        const int j = bonds[count + idx];
        const int type = bonds[2 * count + idx];
        double dx = xyz[i] - xyz[j];
        double dy = xyz[n + i] - xyz[n + j];
        double dz = xyz[2 * n + i] - xyz[2 * n + j];
        double rr = 0.0;
        if constexpr (std::is_same_v<Cell, Box>)
        {
            box.min_image(dx, dy, dz);
            rr = dx * dx + dy * dy + dz * dz;
        }
        else
        {
            rr = box.distance_squared(dx, dy, dz);
        }
        double r = -1;
        for (int s = 0; s < terms; ++s)
        {
            const auto* table = coefficients + 2 * s * ntypes;
            const double k = table[type];
            const double rest = table[ntypes + type];
            if (rest == 0)
            {
                energy[s >= na] += k * rr;
            }
            else
            {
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
    if (threadIdx.x == 0)
    {
        atomicAdd(result, pair[0]);
        atomicAdd(result + 1, pair[1]);
    }
}
} // namespace

struct HarmonicEndpointWork::State
{
    thrust::device_vector<int> bonds;
    thrust::device_vector<double> coefficients;
    int count = 0, ntypes = 0;
    double* host = nullptr;

    StorageReal* positions = nullptr;

    State() = default;
    ~State()
    {
        if (positions)
            cudaFreeHost(positions);
        if (host)
            cudaFreeHost(host);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    thrust::device_vector<StorageReal> xyz;
    thrust::device_vector<double> energy;
};

HarmonicEndpointWork::HarmonicEndpointWork() = default;
HarmonicEndpointWork::~HarmonicEndpointWork() = default;

std::span<StorageReal> HarmonicEndpointWork::staging()
{
    if (!state_)
        return {};
    return {state_->positions, state_->xyz.size()};
}

std::array<double, 2> HarmonicEndpointWork::run(const cpu::Frame& frame,
                                                const std::vector<cpu::task::BondHarmonicParams>& a,
                                                const std::vector<cpu::task::BondHarmonicParams>& b,
                                                std::span<const StorageReal> coordinates)
{
    const int n = frame.nlocal();
    if (!frame.has_bonded())
        return {};
    if (!state_)
    {
        const auto& rows = frame.meta.get(cpu::kTagIndex);
        const auto counts = frame.span(kAtom_num_bond);
        const auto partners = frame.span(kAtom_bond_atom);
        const auto types = frame.span(kAtom_bond_type);
        int count = 0;
        for (int i = 0; i < n; ++i)
            count += counts[i];
        if (!count)
            return {};
        std::vector<int> bonds(3 * count);
        int idx = 0;
        int highest = -1;
        for (int i = 0; i < n; ++i)
        {
            for (int m = 0; m < counts[i]; ++m)
            {
                const int t = types(i, m);
                if (t < 0)
                    throw std::invalid_argument("negative bond type");
                highest = std::max(highest, t);
                bonds[idx] = i;
                bonds[count + idx] = rows.at(partners(i, m));
                bonds[2 * count + idx] = t;
                ++idx;
            }
        }
        // Each term has two contiguous type-indexed columns, K then r0.
        const int ntypes = highest + 1;
        std::vector<double> coefficients;
        for (const auto* endpoint : {&a, &b})
        {
            for (const auto& p : *endpoint)
            {
                if (p.K.size() <= static_cast<size_t>(highest) || p.K.size() != p.r0.size())
                    throw std::invalid_argument("BondHarmonic needs K and r0 for every raw bond type");
                for (const auto* column : {&p.K, &p.r0})
                    coefficients.insert(coefficients.end(), column->begin(), column->begin() + ntypes);
            }
        }
        auto state = std::make_unique<State>();
        state->count = count;
        state->ntypes = ntypes;
        state->bonds = bonds;
        state->coefficients = coefficients;
        ATV_CUDA_CHECK(cudaMallocHost(&state->host, 2 * sizeof(double)));
        state->xyz.resize(3 * n);
        ATV_CUDA_CHECK(cudaMallocHost(&state->positions, state->xyz.size() * sizeof(StorageReal)));
        state->energy.resize(2);
        state_ = std::move(state);
    }
    auto& d = *state_;
    auto* xyz = thrust::raw_pointer_cast(d.xyz.data());
    auto* energy = thrust::raw_pointer_cast(d.energy.data());
    if (!coordinates.empty())
    {
        if (coordinates.size() != d.xyz.size())
            throw std::invalid_argument("coordinate staging size mismatch");
        ATV_CUDA_CHECK(cudaMemcpyAsync(xyz, coordinates.data(), coordinates.size_bytes(), cudaMemcpyHostToDevice));
    }
    else
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(xyz, frame.span(key).data(), n * sizeof(StorageReal), cudaMemcpyHostToDevice));
            xyz += n;
        }
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(energy, 0, 2 * sizeof(double)));
    auto launch = [&](auto box) {
        endpoint_energies<<<grid_size(d.count), kDefaultBlock>>>(
            thrust::raw_pointer_cast(d.bonds.data()), d.count, thrust::raw_pointer_cast(d.coefficients.data()),
            d.ntypes, a.size(), a.size() + b.size(), thrust::raw_pointer_cast(d.xyz.data()), n, box, energy);
    };
    if (frame.box.is_orthorhombic())
    {
        geom_t cell[9];
        for (int k = 0; k < 9; ++k)
            cell[k] = frame.box.cell()(k / 3, k % 3);
        Box box;
        box.assign_cell(cell);
        launch(box);
    }
    else
    {
        cpu::internal::MicMatrix q;
        cpu::internal::MicMatrix r;
        cpu::internal::mic_reduce(frame.box.cell(), q, r);
        ReducedCell reduced;
        std::ranges::copy(q, reduced.q);
        std::ranges::copy(r, reduced.r);
        launch(reduced);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
    // A public snapshot is one complete run. Retrieve only its two scalars.
    ATV_CUDA_CHECK(cudaMemcpyAsync(d.host, energy, 2 * sizeof(double), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return {d.host[0], d.host[1]};
}
} // namespace ATV::cuda::internal
