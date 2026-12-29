/// @file cuda/device/blas_error.cuh
/// @brief Error checks of cuBLAS and cuSOLVER calls, the counterpart of ATV_CUDA_CHECK.
#pragma once

#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <source_location>
#include <stdexcept>
#include <string>

namespace ATV::cuda
{

/// @brief Throw std::runtime_error when a cuBLAS call failed.
/// @param status Return code of the call.
/// @param at     The place of the call.
inline void check_blas(cublasStatus_t status, const std::source_location& at = std::source_location::current())
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuBLAS error: status " + std::to_string(static_cast<int>(status)) + " at " +
                                 at.file_name() + ":" + std::to_string(at.line()));
    }
}

/// @brief Throw std::runtime_error when a cuSOLVER call failed.
/// @param status Return code of the call.
/// @param at     The place of the call.
inline void check_solver(cusolverStatus_t status, const std::source_location& at = std::source_location::current())
{
    if (status != CUSOLVER_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuSOLVER error: status " + std::to_string(static_cast<int>(status)) + " at " +
                                 at.file_name() + ":" + std::to_string(at.line()));
    }
}

} // namespace ATV::cuda
