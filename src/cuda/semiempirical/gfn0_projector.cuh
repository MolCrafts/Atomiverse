/// @file src/cuda/semiempirical/gfn0_projector.cuh
/// @brief Trace-correcting purification for the closed-shell density.
#pragma once

// Niklasson, Phys. Rev. B 66, 155115 (2002). SP2 needs only the occupied
// projector. cuBLAS forms the symmetric squares for all sizes, including
// matrices larger than shared memory.
// A fixed budget bounds the product cost. A narrow or vanishing gap
// can exhaust it, in which case the device diagonalizes F instead.
constexpr int projection_steps = 36;

__global__ void spectral_bound(System s)
{
    const int col = blockIdx.x;
    double sum = 0;
    for (int row = threadIdx.x; row < s.m; row += blockDim.x)
        sum += fabs(s.h[col * s.m + row]);
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage temp;
    const double bound = Reduce(temp).Sum(sum);
    if (!threadIdx.x)
        atomic_max_nonneg(s.eps, bound);
}

// eps stores the spectral bound followed by one trace per polynomial.
// The descending affine seed places the lowest eigenvalues nearest one.
__global__ void seed_density(System s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m;
    const int col = i / s.m;
    const double h = s.h[row >= col ? i : row * s.m + col];
    const double x = 0.5 * (static_cast<double>(row == col) - h / (s.eps[0] > 0 ? s.eps[0] : 1.));
    s.p[i] = x;
    if (row == col)
        atomicAdd(s.eps + 1, x);
}

__global__ void update_density(System s, int step, int* retry)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m;
    const int col = i / s.m;
    const double square = s.w[row >= col ? i : row * s.m + col];
    const double error = s.eps[step + 1] - s.occupied;
    if (step == projection_steps)
    {
        if (!(fabs(square - s.p[i]) <= 2e-14 && fabs(error) <= 1e-10))
            atomicExch(retry, 1);
        return;
    }
    // Alternate near the target to avoid amplifying roundoff at either end.
    const bool lower = fabs(error) < 1e-10 ? (step & 1) != 0 : error > 0;
    const double x = lower ? square : 2 * s.p[i] - square;
    s.p[i] = x;
    if (row == col)
        atomicAdd(s.eps + step + 2, x);
}

// Set the conditional node only after every block checked idempotence.
// Clear the two status words even when no eigensolve is necessary.
__global__ void choose_solver(System s, int* info, cudaGraphConditionalHandle handle)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Use the same triangle of F in purification, diagonalization and F P.
    if (i < s.m * s.m && i % s.m < i / s.m)
        s.h[i] = s.h[(i % s.m) * s.m + i / s.m];
    if (i < 2)
        info[i] = 0;
    if (i == 0)
        cudaGraphSetConditional(handle, static_cast<unsigned>(info[2]));
}

// The Jacobi rotations of a retry let the norms of the eigenvectors drift
// by about 1e-13, which would scale the density and all its forces.
__global__ void normalize_orbitals(System s, const int* retry)
{
    if (!*retry)
        return;
    double* u = s.p + blockIdx.x * s.m;
    double sum = 0;
    for (int row = threadIdx.x; row < s.m; row += blockDim.x)
        sum += u[row] * u[row];
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage temp;
    __shared__ double scale;
    const double norm2 = Reduce(temp).Sum(sum);
    if (!threadIdx.x)
        scale = 1 / sqrt(norm2);
    __syncthreads();
    for (int row = threadIdx.x; row < s.m; row += blockDim.x)
        u[row] *= scale;
}

__global__ void spin_density(System s, const int* retry)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m;
    const int col = i / s.m;
    s.p[i] = 2 * (*retry ? s.w[row >= col ? i : row * s.m + col] : s.p[i]);
}

__global__ void band_energy(System s)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m)
    {
        const int ii = i * (s.m + 1);
        atomicAdd(s.energy, s.w[ii]);
    }
}
