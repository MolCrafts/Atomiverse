#pragma once
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/linalg/batched_eigen.cuh"
#include "jacobi.cuh"
#include "scf_control.cuh"
#include <type_traits>

namespace ATV::cuda::gpw::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): each file that includes these kernels needs its own
namespace
{

#ifndef ATV_GPU_HIP
// Reserve the solver of the actual orthogonalized rank during setup, including ragged k meshes.
template <class Scalar, class T>
void reserve_eigen(cusolverDnHandle_t solver, linalg::BatchedEigen& batched, int m, T*& work, size_t& capacity,
                   int& blocks)
{
    if (m <= batched_rank_limit)
    {
        batched.reserve(solver, !std::is_same_v<Scalar, double>, m, 1);
        return;
    }
    int id = 0;
    int supported = 0;
    ATV_CUDA_CHECK(cudaGetDevice(&id));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, id));
    if (!supported)
        throw std::runtime_error("GPW: dense Jacobi requires cooperative launch");
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, id));
    const size_t device =
        sizeof(Scalar) * static_cast<size_t>(m) * m + sizeof(Pivot<Scalar>) * ((m + 1) / 2) + sizeof(int);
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
