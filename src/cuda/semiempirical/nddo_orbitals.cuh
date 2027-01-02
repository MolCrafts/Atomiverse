/// @file cuda/semiempirical/nddo_orbitals.cuh
/// @brief Schedule short orbital transforms by column to expose parallel work.
#pragma once
#include "atomiverse/cuda/device/blas_error.cuh"

namespace ATV::cuda::semiempirical::internal
{
// Dense tiles leave most of the GPU idle on short bases. Treat each
// orbital as a separate vector in a batch sharing the same left operator.
inline void transform_orbitals(cublasHandle_t blas, cublasOperation_t left, cublasOperation_t right, int rows,
                               int columns, int inner, const double* alpha, const double* op, int ld,
                               const double* orbitals, int stride, const double* beta, double* result, int pitch)
{
#ifndef ATV_GPU_HIP
    if (rows <= 128 && columns <= 128 && inner <= 128)
    {
        const bool transposed = left == CUBLAS_OP_T;
        const int increment = right == CUBLAS_OP_T ? stride : 1;
        const int spacing = right == CUBLAS_OP_T ? 1 : stride;
        check_blas(cublasDgemvStridedBatched(blas, left, transposed ? inner : rows, transposed ? rows : inner, alpha,
                                             op, ld, 0, orbitals, increment, spacing, beta, result, 1, pitch, columns));
        return;
    }
#endif
    check_blas(
        cublasDgemm(blas, left, right, rows, columns, inner, alpha, op, ld, orbitals, stride, beta, result, pitch));
}
} // namespace ATV::cuda::semiempirical::internal
