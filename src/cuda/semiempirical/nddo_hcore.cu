/// @file cuda/semiempirical/nddo_hcore.cu
/// @brief Native device CHNO analytic-STO Hcore and AM1/RM1 core repulsion.
/// Uses the validated n=1/2 diat2 formulas in cpu/semiempirical/nddo_overlap.cpp
/// and the correction model in cpu/semiempirical/nddo_hcore.cpp. Coordinates,
/// matrices and reductions stay on the caller's device stream.
#include "atomiverse/cuda/semiempirical/internal/nddo_hcore.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "nddo_one_electron.cuh"
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
namespace
{

__global__ void validate_atoms(int n_atoms, const NDDOAtom* atoms, const double* x, const double* y, const double* z,
                               int* status)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms)
        return;
    const auto& a = atoms[i];
    if ((a.atomic_number != 1 && a.atomic_number != 6 && a.atomic_number != 7 && a.atomic_number != 8) ||
        a.n_orbitals != (a.atomic_number == 1 ? 1 : 4))
        atomicMax(status, 2);
    if (!isfinite(x[i]) || !isfinite(y[i]) || !isfinite(z[i]))
        atomicMax(status, 1);
}

__global__ void hcore_pairs(NddoPairs pairs, int n, const NDDOAtom* atoms, const double* x, const double* y,
                            const double* z, double* matrix, double* core_energy, int* status)
{
    if (incomplete_rows(pairs, status))
        return;
    const auto [ia, ja] = pairs.entries[blockIdx.x];
    __shared__ double inverse[13], radial[22], axes[9], overlap[5];
    __shared__ double distance;
    using Reduce = cub::WarpReduce<double, warp::kSubgroupSize>;
    __shared__ Reduce::TempStorage reduction;
    const int lane = threadIdx.x;
    __shared__ int invalid;
    // Read the shared error word atomically: other blocks may publish a
    // geometry failure concurrently. Unsupported identities stop every block.
    if (threadIdx.x == 0)
        invalid = static_cast<int>(atomicAdd(status, 0) == 2);
    __syncthreads();
    if (invalid)
        return;
    // Every lane must finish reading the identity flag before lane 0 reuses
    // the shared word for geometry validation (independent warp scheduling).
    __syncthreads();
    if (threadIdx.x == 0)
    {
        const double dx = x[ja] - x[ia];
        const double dy = y[ja] - y[ia];
        const double dz = z[ja] - z[ia];
        distance = sqrt(dx * dx + dy * dy + dz * dz);
        invalid = static_cast<int>(!isfinite(distance) || distance < 1e-12);
        if (!invalid)
            detail::pair_axes(dx, dy, dz, distance, axes);
    }
    __syncthreads();
    if (invalid)
    {
        atomicMax(status, 1);
        return;
    }
    const auto& ai = atoms[ia];
    const auto& aj = atoms[ja];
    detail::radial_integrals<false>(ai, aj, distance, inverse, radial);
    const double integral = lane < 5 ? detail::sto_overlap(ai, aj, distance, lane) : 0.;
    if (lane < 5)
        overlap[lane] = integral;
    __syncthreads();
    const double core = Reduce(reduction).Sum(detail::core_repulsion(ai, aj, distance, radial[0], lane));
    if (__syncthreads_or(static_cast<int>(!isfinite(integral) || (lane < 22 && !isfinite(radial[lane])) ||
                                          (lane == 0 && !isfinite(core)))))
    {
        atomicMax(status, 1);
        return;
    }
    if (lane == 0)
        atomicAdd(core_energy, core);
    // Cross-atom resonance block: only this pair owns these matrix entries.
    if (lane < ai.n_orbitals * aj.n_orbitals)
    {
        const int a = lane / aj.n_orbitals;
        const int b = lane % aj.n_orbitals;
        const double h = detail::resonance(ai, aj, a, b, axes, overlap);
        matrix[static_cast<std::size_t>(aj.first_ao + b) * n + ai.first_ao + a] = h;
        matrix[static_cast<std::size_t>(ai.first_ao + a) * n + aj.first_ao + b] = h;
    }
    // Every pair contributes electron-core attraction to its two atom blocks.
    for (int side = 0; side < 2; ++side)
    {
        const auto& a = side == 0 ? ai : aj;
        const double charge = side == 0 ? aj.core_charge : ai.core_charge;
        if (lane >= a.n_orbitals * a.n_orbitals)
            continue;
        const int mu = lane / a.n_orbitals;
        const int nu = lane % a.n_orbitals;
        const double value = detail::attraction(side, mu, nu, radial, axes);
        atomicAdd(matrix + static_cast<std::size_t>(a.first_ao + nu) * n + a.first_ao + mu, -charge * value);
    }
}
} // namespace

void hcore(const NddoRows& rows, int n_orbitals, const NDDOAtom* atoms, const double* x, const double* y,
           const double* z, double* matrix, double* core_repulsion, int* status, cudaStream_t stream)
{
    if (!x || !y || !z || !core_repulsion || !status || matrix == core_repulsion)
        throw std::invalid_argument("NDDO Hcore requires separate device arrays and scalars");
    const int n_atoms = rows.atoms();
    one_center_hcore(n_atoms, n_orbitals, atoms, matrix, stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(core_repulsion, 0, sizeof(double), stream));
    validate_atoms<<<grid_size(n_atoms), kDefaultBlock, 0, stream>>>(n_atoms, atoms, x, y, z, status);
    ATV_CUDA_CHECK(cudaGetLastError());
    if (rows.size() > 0)
    {
        hcore_pairs<<<rows.size(), warp::kSubgroupSize, 0, stream>>>(rows.view(), n_orbitals, atoms, x, y, z, matrix,
                                                                     core_repulsion, status);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ATV::cuda::semiempirical::internal
