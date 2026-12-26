#include "atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/ts_pairs.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::scf::internal {
namespace {
using dispersion::internal::TsAtom;
using dispersion::internal::TsPair;
constexpr int width = 16;

__global__ void scale(int n, const TsAtom* atoms, const double* volumes,
                      TsAtom* scaled, TsContribution* result, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    result[i] = {};
    const double v = volumes[i];
    scaled[i] = atoms[i].scaled(v);
    if (!(v > 0) || !isfinite(scaled[i].c6))
        atomicExch(invalid, 1);
}

struct Add {
    __device__ TsContribution operator()(TsContribution a,
                                         TsContribution b) const {
        return {a.energy + b.energy, a.adjoint + b.adjoint, a.fx + b.fx,
                a.fy + b.fy, a.fz + b.fz};
    }
};

__device__ void accumulate(TsContribution& dst, TsContribution t) {
    atomicAdd(&dst.adjoint, t.adjoint);
    atomicAdd(&dst.fx, t.fx);
    atomicAdd(&dst.fy, t.fy);
    atomicAdd(&dst.fz, t.fz);
}

__global__ void pairs(int n, const double* xyz, const TsAtom* atoms,
                      const double* v, double sr, double damping,
                      const TsAtom* scaled, TsContribution* result,
                      int* invalid) {
    using Reduce = cub::WarpReduce<TsContribution, width>;
    __shared__ Reduce::TempStorage temp[width];
    __shared__ TsContribution transpose[width][width + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    // Row i starts at triangular number i(i+1)/2.
    const unsigned tile = blockIdx.x;
    const unsigned i = static_cast<unsigned>((sqrt(8.0 * tile + 1) - 1) * 0.5);
    const unsigned j = tile - i * (i + 1) / 2;
    const int a = i * width + y;
    const int base = j * width;
    const int b = base + x;
    TsContribution left{}, right{};
    if (a < n && b < n && a > b) {
        const double dx = xyz[3 * a] - xyz[3 * b],
                     dy = xyz[3 * a + 1] - xyz[3 * b + 1],
                     dz = xyz[3 * a + 2] - xyz[3 * b + 2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r > 0 && isfinite(r)) {
            const TsPair pair{atoms[a].combine(atoms[b]), sr, damping};
            const auto t = pair.evaluate(r, v[a], v[b], scaled[a].radius,
                                         scaled[b].radius);
            const double f = -t.dr / r;
            left = {t.energy, t.dva, f * dx, f * dy, f * dz};
            right = {0, t.dvb, -left.fx, -left.fy, -left.fz};
        } else {
            atomicExch(invalid, 1);
        }
    }
    transpose[x][y] = right;
    const auto row = Reduce(temp[y]).Reduce(left, Add{});
    __syncthreads();
    const auto col = Reduce(temp[y]).Reduce(transpose[y][x], Add{});
    if (x == 0) {
        if (a < n) {
            atomicAdd(&result[a].energy, row.energy);
            accumulate(result[a], row);
        }
        if (base + y < n)
            accumulate(result[base + y], col);
    }
}
} // namespace

void ts_pairs(int n, const double* xyz, const TsAtom* free_atoms,
              const double* volumes, double sr, double damping, TsAtom* scaled,
              TsContribution* result, int* invalid, cudaStream_t stream) {
    // The triangular launch fits CUDA grid.x through 65535 tile rows.
    if (n < 0 || n > 65535 * width)
        throw std::invalid_argument("TS pair count exceeds CUDA grid range");
    if (n == 0)
        return;
    scale<<<(n + 255) / 256, 256, 0, stream>>>(n, free_atoms, volumes, scaled,
                                               result, invalid);
    ATV_CUDA_CHECK(cudaGetLastError());
    const unsigned tiles = (n + width - 1) / width;
    pairs<<<tiles*(tiles + 1) / 2, dim3(width, width), 0, stream>>>(
        n, xyz, free_atoms, volumes, sr, damping, scaled, result, invalid);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::scf::internal
