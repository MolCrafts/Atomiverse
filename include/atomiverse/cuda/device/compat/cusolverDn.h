#pragma once

#ifdef ATV_GPU_HIP
#include <atomiverse/cuda/device/compat/cuComplex.h>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <cstdint>
#include <hipsolver/hipsolver.h>
#include <rocsolver/rocsolver.h>

#define CUSOLVER_EIG_MODE_NOVECTOR HIPSOLVER_EIG_MODE_NOVECTOR
#define CUSOLVER_EIG_MODE_VECTOR HIPSOLVER_EIG_MODE_VECTOR
#define CUSOLVER_EIG_RANGE_I HIPSOLVER_EIG_RANGE_I
#define CUSOLVER_STATUS_SUCCESS HIPSOLVER_STATUS_SUCCESS
#define CUDA_C_64F HIP_C_64F
#define CUDA_R_64F HIP_R_64F
#define cudaDataType hipDataType
#define cusolverDnCreate hipsolverDnCreate
#define cusolverDnCreateParams hipsolverDnCreateParams
#define cusolverDnCreateSyevjInfo hipsolverDnCreateSyevjInfo
#define cusolverDnDestroy hipsolverDnDestroy
#define cusolverDnDestroyParams hipsolverDnDestroyParams
#define cusolverDnDestroySyevjInfo hipsolverDnDestroySyevjInfo
#define cusolverDnDgeqrf hipsolverDnDgeqrf
#define cusolverDnDgeqrf_bufferSize hipsolverDnDgeqrf_bufferSize
#define cusolverDnDgetrf hipsolverDnDgetrf
#define cusolverDnDgetrf_bufferSize hipsolverDnDgetrf_bufferSize
#define cusolverDnDgetrs hipsolverDnDgetrs
#define cusolverDnDormqr hipsolverDnDormqr
#define cusolverDnDormqr_bufferSize hipsolverDnDormqr_bufferSize
#define cusolverDnDpotrf hipsolverDnDpotrf
#define cusolverDnDpotrfBatched hipsolverDnDpotrfBatched
#define cusolverDnDpotrf_bufferSize hipsolverDnDpotrf_bufferSize
#define cusolverDnDpotrs hipsolverDnDpotrs
#define cusolverDnDsyevd hipsolverDnDsyevd
#define cusolverDnDsyevd_bufferSize hipsolverDnDsyevd_bufferSize
#define cusolverDnDsyevdx hipsolverDnDsyevdx
#define cusolverDnDsyevdx_bufferSize hipsolverDnDsyevdx_bufferSize
#define cusolverDnHandle_t hipsolverDnHandle_t
#define cusolverDnParams_t hipsolverDnParams_t
#define cusolverDnSetStream hipsolverDnSetStream
#define cusolverDnSsyevd hipsolverDnSsyevd
#define cusolverDnSsyevd_bufferSize hipsolverDnSsyevd_bufferSize
#define cusolverDnXsyevjSetMaxSweeps hipsolverDnXsyevjSetMaxSweeps
#define cusolverDnXsyevjSetSortEig hipsolverDnXsyevjSetSortEig
#define cusolverDnXsyevjSetTolerance hipsolverDnXsyevjSetTolerance
#define cusolverDnZheevd hipsolverDnZheevd
#define cusolverDnZheevd_bufferSize hipsolverDnZheevd_bufferSize
#define cusolverEigMode_t hipsolverEigMode_t
#define cusolverStatus_t hipsolverStatus_t
#define syevjInfo_t hipsolverSyevjInfo_t

#ifdef __HIPCC__
// hipSOLVER has no batched eigensolver with a caller-owned workspace. rocSOLVER,
// whose handle it wraps, has one that neither waits for the host nor allocates,
// so that a graph can record it. FP64 matrices only.
namespace ATV::cuda::compat
{
inline rocblas_status syevd_batched(hipsolverDnHandle_t solver, bool vectors, bool lower, std::int64_t n,
                                    hipDataType type, void* matrix, std::int64_t lda, double* levels, double* offdiag,
                                    int* info, std::int64_t count)
{
    auto* const handle = static_cast<rocblas_handle>(solver);
    const auto job = vectors ? rocblas_evect_original : rocblas_evect_none;
    const auto fill = lower ? rocblas_fill_lower : rocblas_fill_upper;
    const auto order = static_cast<rocblas_int>(n);
    const auto pitch = static_cast<rocblas_int>(lda);
    const auto batch = static_cast<rocblas_int>(count);
    if (type == HIP_R_64F)
    {
        return rocsolver_dsyevd_strided_batched(handle, job, fill, order, static_cast<double*>(matrix), pitch, lda * n,
                                                levels, n, offdiag, n, info, batch);
    }
    if (type == HIP_C_64F)
    {
        return rocsolver_zheevd_strided_batched(handle, job, fill, order, static_cast<rocblas_double_complex*>(matrix),
                                                pitch, lda * n, levels, n, offdiag, n, info, batch);
    }
    return rocblas_status_not_implemented;
}

/// rocSOLVER reports success for a matrix that is not finite; its levels are not either.
template <class T>
__global__ void flag_nonfinite_levels(const T* levels, int n, int* info)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        if (!isfinite(levels[static_cast<std::size_t>(blockIdx.x) * n + i]))
            atomicExch(info + blockIdx.x, n);
    }
}

/// The off-diagonal elements come first in the workspace, on a cache line of their own.
inline std::size_t syevd_offdiag_bytes(std::int64_t n, std::int64_t count)
{
    return (static_cast<std::size_t>(n * count) * sizeof(double) + 127) / 128 * 128;
}
} // namespace ATV::cuda::compat

inline hipsolverStatus_t cusolverDnXsyevBatched_bufferSize(hipsolverDnHandle_t solver, hipsolverDnParams_t /*params*/,
                                                           hipsolverEigMode_t job, hipsolverFillMode_t fill,
                                                           std::int64_t n, hipDataType type, const void* matrix,
                                                           std::int64_t lda, hipDataType /*level_type*/,
                                                           const void* levels, hipDataType /*compute_type*/,
                                                           std::size_t* device, std::size_t* host, std::int64_t count)
{
    auto* const handle = static_cast<rocblas_handle>(solver);
    *host = 0;
    if (rocblas_start_device_memory_size_query(handle) != rocblas_status_success)
        return HIPSOLVER_STATUS_INTERNAL_ERROR;
    // A size query reads neither the matrix nor the outputs.
    auto* const some = const_cast<void*>(matrix);
    auto* const real = static_cast<double*>(const_cast<void*>(levels));
    const auto status =
        ATV::cuda::compat::syevd_batched(solver, job == HIPSOLVER_EIG_MODE_VECTOR, fill == HIPSOLVER_FILL_MODE_LOWER, n,
                                         type, some, lda, real, real, reinterpret_cast<int*>(real), count);
    std::size_t bytes = 0;
    if (rocblas_stop_device_memory_size_query(handle, &bytes) != rocblas_status_success ||
        (status != rocblas_status_size_increased && status != rocblas_status_size_unchanged &&
         status != rocblas_status_success))
        return HIPSOLVER_STATUS_INTERNAL_ERROR;
    *device = ATV::cuda::compat::syevd_offdiag_bytes(n, count) + bytes;
    return HIPSOLVER_STATUS_SUCCESS;
}

inline hipsolverStatus_t cusolverDnXsyevBatched(hipsolverDnHandle_t solver, hipsolverDnParams_t /*params*/,
                                                hipsolverEigMode_t job, hipsolverFillMode_t fill, std::int64_t n,
                                                hipDataType type, void* matrix, std::int64_t lda,
                                                hipDataType /*level_type*/, void* levels, hipDataType /*compute_type*/,
                                                void* device, std::size_t device_bytes, void* /*host*/,
                                                std::size_t /*host_bytes*/, int* info, std::int64_t count)
{
    auto* const handle = static_cast<rocblas_handle>(solver);
    const auto offset = ATV::cuda::compat::syevd_offdiag_bytes(n, count);
    if (device_bytes < offset)
        return HIPSOLVER_STATUS_INVALID_VALUE;
    const auto bytes = device_bytes - offset;
    // The handle keeps this workspace: to give it back would allocate. The first call
    // frees the one of its own, which a capture forbids in every other mode.
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    if (hipThreadExchangeStreamCaptureMode(&mode) != hipSuccess)
        return HIPSOLVER_STATUS_INTERNAL_ERROR;
    const auto bound =
        bytes ? rocblas_set_workspace(handle, static_cast<char*>(device) + offset, bytes) : rocblas_status_success;
    if (hipThreadExchangeStreamCaptureMode(&mode) != hipSuccess || bound != rocblas_status_success)
        return HIPSOLVER_STATUS_INTERNAL_ERROR;
    const auto status = ATV::cuda::compat::syevd_batched(
        solver, job == HIPSOLVER_EIG_MODE_VECTOR, fill == HIPSOLVER_FILL_MODE_LOWER, n, type, matrix, lda,
        static_cast<double*>(levels), static_cast<double*>(device), info, count);
    hipStream_t stream = nullptr;
    if (status != rocblas_status_success || rocblas_get_stream(handle, &stream) != rocblas_status_success)
        return HIPSOLVER_STATUS_INTERNAL_ERROR;
    ATV::cuda::compat::flag_nonfinite_levels<<<static_cast<unsigned>(count), 128, 0, stream>>>(
        static_cast<const double*>(levels), static_cast<int>(n), info);
    return hipGetLastError() == hipSuccess ? HIPSOLVER_STATUS_SUCCESS : HIPSOLVER_STATUS_INTERNAL_ERROR;
}

// Jacobi in rocSOLVER reads its norm on the host, which a graph cannot record. The solver
// above returns the same sorted pairs.
inline hipsolverStatus_t cusolverDnDsyevjBatched_bufferSize(hipsolverDnHandle_t solver, hipsolverEigMode_t job,
                                                            hipsolverFillMode_t fill, int n, const double* matrix,
                                                            int lda, const double* levels, int* size,
                                                            hipsolverSyevjInfo_t /*params*/, int count)
{
    std::size_t device = 0;
    std::size_t host = 0;
    const auto status = cusolverDnXsyevBatched_bufferSize(solver, nullptr, job, fill, n, HIP_R_64F, matrix, lda,
                                                          HIP_R_64F, levels, HIP_R_64F, &device, &host, count);
    *size = static_cast<int>((device + sizeof(double) - 1) / sizeof(double));
    return status;
}

inline hipsolverStatus_t cusolverDnDsyevjBatched(hipsolverDnHandle_t solver, hipsolverEigMode_t job,
                                                 hipsolverFillMode_t fill, int n, double* matrix, int lda,
                                                 double* levels, double* device, int size, int* info,
                                                 hipsolverSyevjInfo_t /*params*/, int count)
{
    return cusolverDnXsyevBatched(solver, nullptr, job, fill, n, HIP_R_64F, matrix, lda, HIP_R_64F, levels, HIP_R_64F,
                                  device, static_cast<std::size_t>(size) * sizeof(double), nullptr, 0, info, count);
}
#endif
#else
#include <cusolverDn.h>
#endif
