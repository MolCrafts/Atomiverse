#pragma once

#ifdef ATV_GPU_HIP
#include <atomiverse/cuda/device/compat/cuComplex.h>
#include <hipblas/hipblas.h>

#define CUBLAS_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER
#define CUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define CUBLAS_OP_C HIPBLAS_OP_C
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_POINTER_MODE_DEVICE HIPBLAS_POINTER_MODE_DEVICE
#define CUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#define CUBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define cublasCreate hipblasCreate
#define cublasDaxpy hipblasDaxpy
#define cublasDdgmm hipblasDdgmm
#define cublasDdot hipblasDdot
#define cublasDestroy hipblasDestroy
#define cublasDgemm hipblasDgemm
#define cublasDgemmBatched hipblasDgemmBatched
#define cublasDgemmStridedBatched hipblasDgemmStridedBatched
#define cublasDgemv hipblasDgemv
#define cublasDnrm2 hipblasDnrm2
#define cublasDscal hipblasDscal
#define cublasDsyrk hipblasDsyrk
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
#define cublasSnrm2 hipblasSnrm2
#define cublasSscal hipblasSscal
#define cublasSsyrk hipblasSsyrk
#define cublasStatus_t hipblasStatus_t
#define cublasZaxpy hipblasZaxpy
#define cublasZcopy hipblasZcopy
#define cublasZdotc hipblasZdotc
#define cublasZdscal hipblasZdscal
#define cublasZgemm hipblasZgemm
#define cublasZgemv hipblasZgemv
#else
#include <cublas_v2.h>
#endif
