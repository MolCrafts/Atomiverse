#pragma once
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#include "atomiverse/cuda/device/error.cuh"
#include "jacobi.cuh"
#include "scf_control.cuh"

namespace ATV::cuda::gpw::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): each file that includes these kernels needs its own
namespace
{

#ifndef ATV_GPU_HIP
// XsyevBatched with a single matrix avoids the host norm read in syevd.
// Probe the actual orthogonalized rank during setup, including ragged k meshes.
template <class Scalar, class T>
void reserve_eigen(cusolverDnHandle_t solver, void*& params, cudaDataType type, int m, void* matrix, double* levels,
                   T*& work, size_t& capacity, int& blocks)
{
    size_t device = 0;
    size_t host = 0;
    if (m > batched_rank_limit)
    {
        int id = 0;
        int supported = 0;
        ATV_CUDA_CHECK(cudaGetDevice(&id));
        ATV_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, id));
        if (!supported)
            throw std::runtime_error("GPW: dense Jacobi requires cooperative launch");
        ATV_CUDA_CHECK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, id));
        device = sizeof(Scalar) * static_cast<size_t>(m) * m + sizeof(Pivot<Scalar>) * ((m + 1) / 2) + sizeof(int);
    }
    else
    {
        if (!params)
        {
            cusolverDnParams_t p = nullptr;
            if (cusolverDnCreateParams(&p) != CUSOLVER_STATUS_SUCCESS)
                throw std::runtime_error("GPW: creating eigensolver parameters failed");
            params = p;
        }
        if (cusolverDnXsyevBatched_bufferSize(solver, static_cast<cusolverDnParams_t>(params), CUSOLVER_EIG_MODE_VECTOR,
                                              CUBLAS_FILL_MODE_LOWER, m, type, matrix, m, CUDA_R_64F, levels, type,
                                              &device, &host, 1) != CUSOLVER_STATUS_SUCCESS ||
            host)
            throw std::runtime_error("GPW: no device-only batched eigensolver for rank " + std::to_string(m));
    }
    if (device > capacity)
    {
        ATV_CUDA_CHECK(cudaFree(work));
        work = nullptr;
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&work, device));
        capacity = device;
    }
}
#endif

__global__ void latch_info(ScfControl* control, const int* info)
{
    if (control->updating() && *info)
        control->error = *info;
}

// The solver and GEMMs always write scratch. Only the successful trial can
// change accepted orbitals, density or spectrum, even for an empty spin.
template <class T>
__global__ void commit_eigen(const ScfControl* control, int n, int m, const T* p, const T* c, const double* levels,
                             T* accepted_p, T* accepted_c, double* accepted_levels)
{
    if (control && !control->updating())
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        accepted_p[i] = p[i];
    if (i < n * m)
        accepted_c[i] = c[i];
    if (i < m)
        accepted_levels[i] = levels[i];
}

} // namespace
} // namespace ATV::cuda::gpw::internal
