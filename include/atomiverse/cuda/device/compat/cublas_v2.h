#pragma once

#ifdef ATV_GPU_HIP
#include <atomiverse/cuda/device/compat/cuComplex.h>
#include <cstddef>
#include <hipblas/hipblas.h>

#define CUBLAS_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#define CUBLAS_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER
#define CUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define CUBLAS_OP_C HIPBLAS_OP_C
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_POINTER_MODE_DEVICE HIPBLAS_POINTER_MODE_DEVICE
#define CUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#define CUBLAS_SIDE_LEFT HIPBLAS_SIDE_LEFT
#define CUBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define cublasCreate hipblasCreate
#define cublasDaxpy hipblasDaxpy
#define cublasDcopy hipblasDcopy
#define cublasDdgmm hipblasDdgmm
#define cublasDdot hipblasDdot
#define cublasDestroy hipblasDestroy
#define cublasDgemm hipblasDgemm
#define cublasDgemmStridedBatched hipblasDgemmStridedBatched
#define cublasDgemv hipblasDgemv
#define cublasDgetrfBatched hipblasDgetrfBatched
#define cublasDgetrsBatched hipblasDgetrsBatched
#define cublasDnrm2 hipblasDnrm2
#define cublasDscal hipblasDscal
#define cublasDsymm hipblasDsymm
#define cublasDsymv hipblasDsymv
#define cublasDsyrk hipblasDsyrk
#define cublasDtrsm hipblasDtrsm
#define cublasDznrm2 hipblasDznrm2
#define cublasFillMode_t hipblasFillMode_t
#define cublasGetPointerMode hipblasGetPointerMode
#define cublasGetStream hipblasGetStream
#define cublasHandle_t hipblasHandle_t
#define cublasOperation_t hipblasOperation_t
#define cublasPointerMode_t hipblasPointerMode_t
#define cublasSaxpy hipblasSaxpy
#define cublasSdot hipblasSdot
#define cublasSetPointerMode hipblasSetPointerMode
#define cublasSetStream hipblasSetStream
#define cublasSgemm hipblasSgemm
#define cublasSideMode_t hipblasSideMode_t
#define cublasSnrm2 hipblasSnrm2
#define cublasSscal hipblasSscal
#define cublasStatus_t hipblasStatus_t
#define cublasZaxpy hipblasZaxpy
#define cublasZcopy hipblasZcopy
#define cublasZdscal hipblasZdscal
#define cublasZgemm hipblasZgemm
#define cublasZgemmStridedBatched hipblasZgemmStridedBatched
#define cublasZgemv hipblasZgemv

// rocBLAS keeps the device memory of its handle; there is no caller workspace.
inline hipblasStatus_t cublasSetWorkspace(hipblasHandle_t /*handle*/, void* /*workspace*/, std::size_t /*bytes*/)
{
    return HIPBLAS_STATUS_SUCCESS;
}
#else
#include <cublas_v2.h>
#endif
