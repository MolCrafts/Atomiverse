/// Occupied-virtual refinement for restricted ion densities.
#pragma once

#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
constexpr int ion_width = NddoWorkspace::kMaxUhfOrbitals;
using IonMatrix = double[ion_width][ion_width + 1];

// Transform the new Fock matrix into the last exact orbital basis.
// Gershgorin separation must certify that the low cluster still contains
// exactly occ orbitals. The gap and all radii are in eV.
__device__ bool separated_blocks(int n, int occ, const double* c, const IonMatrix& f, IonMatrix& a, IonMatrix& product)
{
    const int lane = threadIdx.x;
    for (int k = lane; k < n * n; k += blockDim.x)
    {
        const int i = k % n;
        const int j = k / n;
        double sum = 0.;
        for (int l = 0; l < n; ++l)
            sum += f[i][l] * c[j * n + l];
        product[j][i] = sum;
    }
    __syncthreads();
    for (int k = lane; k < n * n; k += blockDim.x)
    {
        const int i = k % n;
        const int j = k / n;
        if (i < j)
            continue;
        double sum = 0.;
        for (int l = 0; l < n; ++l)
            sum += c[i * n + l] * product[j][l];
        a[i][j] = a[j][i] = sum;
    }
    __syncthreads();
    bool unsafe = false;
    if (lane < n)
    {
        const double mid = .5 * (a[occ - 1][occ - 1] + a[occ][occ]);
        double radius = 0.;
        for (int i = 0; i < n; ++i)
        {
            if (i != lane)
                radius += fabs(a[lane][i]);
        }
        const double distance = lane < occ ? mid - a[lane][lane] : a[lane][lane] - mid;
        unsafe = !(distance >= .5 && radius <= 1.e-3);
    }
    return __syncthreads_or(static_cast<int>(unsafe)) == 0;
}

// Solve A_vo + A_vv T = T (A_oo + A_ov T) by diagonal preconditioning.
// Every lane updates one independent amplitude, with a common retry vote.
__device__ bool refine_amplitudes(int n, int occ, const IonMatrix& a, IonMatrix& t, IonMatrix& product)
{
    const int lane = threadIdx.x;
    const int i = lane / occ + occ;
    const int j = lane % occ;
    double amplitude = 0.;
    for (int step = 0; step < 5; ++step)
    {
        if (i < n)
            t[i][j] = amplitude;
        __syncthreads();
        for (int k = lane; k < occ * occ; k += blockDim.x)
        {
            const int row = k / occ;
            double sum = a[row][k % occ];
            for (int l = occ; l < n; ++l)
                sum += a[row][l] * t[l][k % occ];
            product[row][k % occ] = sum;
        }
        __syncthreads();
        double residual = 0.;
        if (i < n)
        {
            residual = a[i][j];
            for (int l = occ; l < n; ++l)
                residual += a[i][l] * t[l][j];
            for (int l = 0; l < occ; ++l)
                residual -= t[i][l] * product[l][j];
        }
        if (!__syncthreads_or(static_cast<int>(!(fabs(residual) <= 1.e-15))))
            return true;
        if (i < n)
            amplitude += residual / (a[j][j] - a[i][i]);
        if (__syncthreads_or(static_cast<int>(!(fabs(amplitude) <= 5.e-7))))
            return false;
    }
    return false;
}

// Orthonormalize [I;T] through second order. With at most 256 amplitudes
// of magnitude <= 5e-7, ||T||_F <= 8e-6 and the omitted cubic term is
// below 3e-16. The exact basis is left untouched for the next iteration.
__device__ bool refine_occupied(int n, int occ, const double* c, const IonMatrix& f, double* next)
{
    __shared__ IonMatrix a;
    __shared__ IonMatrix t;
    __shared__ IonMatrix product;
    if (!separated_blocks(n, occ, c, f, a, product) || !refine_amplitudes(n, occ, a, t, product))
        return false;
    for (int k = threadIdx.x; k < occ * occ; k += blockDim.x)
    {
        const int i = k / occ;
        const int j = k % occ;
        double sum = 0.;
        for (int l = occ; l < n; ++l)
            sum += t[l][i] * t[l][j];
        t[i][j] = -.5 * sum;
    }
    __syncthreads();
    for (int k = threadIdx.x; k < n * occ; k += blockDim.x)
    {
        const int i = k % n;
        const int j = k / n;
        double sum = 0.;
        for (int l = 0; l < n; ++l)
            sum += c[l * n + i] * t[l][j];
        product[i][j] = c[k] + sum;
    }
    __syncthreads();
    for (int k = threadIdx.x; k < n * n; k += blockDim.x)
    {
        const int i = k % n;
        const int j = k / n;
        if (i < j)
            continue;
        double sum = 0.;
        for (int l = 0; l < occ; ++l)
            sum += product[i][l] * product[j][l];
        next[k] = next[i * n + j] = 2 * sum;
    }
    return true;
}
} // namespace
} // namespace ATV::cuda::semiempirical::internal
