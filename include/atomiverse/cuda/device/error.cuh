/// @file cuda/device/error.cuh
/// @brief Project-wide CUDA error checking.
///
/// Usable from any .cu file. Throws std::runtime_error on failure.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace ATV::cuda
{

/// @brief Throw the runtime_error "<where>: <CUDA error text>".
///
/// The runtime also keeps `err` as this thread's last error until somebody
/// reads it. The exception reports it, so it is cleared here: a caller that
/// catches the exception and goes on must not see it again from the
/// `cudaGetLastError()` that follows its next kernel launch.
/// @param err   Failed return code of a CUDA runtime call.
/// @param where What failed.
[[noreturn]] inline void throw_error(cudaError_t err, const std::string& where)
{
    cudaGetLastError();
    throw std::runtime_error(where + ": " + cudaGetErrorString(err));
}

/// @brief Check a CUDA Runtime API call and throw on failure.
/// @param err   Return code from a CUDA runtime call.
/// @param file  Source file (__FILE__).
/// @param line  Source line (__LINE__).
inline void check(cudaError_t err, const char* file, int line)
{
    if (err != cudaSuccess)
        throw_error(err, std::string("CUDA error at ") + file + ":" + std::to_string(line));
}

} // namespace ATV::cuda

/// @brief Check a CUDA runtime call; throws std::runtime_error on failure.
#define ATV_CUDA_CHECK(err) ::ATV::cuda::check((err), __FILE__, __LINE__)
