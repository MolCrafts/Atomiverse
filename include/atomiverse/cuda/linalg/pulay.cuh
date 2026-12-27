/// @file cuda/linalg/pulay.cuh
/// @brief Device Pulay coefficient solve used by CUDA CDIIS.
///
/// The bordered system is the same one as `cpu::linalg::pulay_coefficients`:
/// [Gram, -1; -1, 0] c = [0; -1], factored with pivoted LU. Conditional graphs
/// use cuBLAS batch-one LU with two pointer slots in workspace. A singular or
/// nonfinite factorization writes a one-hot coefficient on `latest` so the
/// mixer keeps that history vector and nothing else.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda::linalg {

void solve_pulay(cusolverDnHandle_t solver, cudaStream_t stream,
                 const prec_t* gram, prec_t* augmented, prec_t* coefficients,
                 prec_t* workspace, int* pivots, int* info, int m, int latest,
                 cublasHandle_t capture_blas);

} // namespace ATV::cuda::linalg
