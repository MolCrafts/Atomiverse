/// @file cuda/scf/internal/nuclear_charges.cuh
/// @brief Setup read of the nuclear charges of a parent's device Frame.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::scf::internal
{

/// @brief Copy the atomic numbers of a device Frame to the host.
///
/// Waits for the stream: call it once while a nested method is built. The
/// driver rejects a change of the species while the method is mounted.
/// @param method Class name for the error message.
/// @throws std::invalid_argument without atoms or without a species column.
static inline void read_atomic_numbers(std::vector<int>& numbers, const cuda::Frame& frame, void* stream,
                                       const char* method)
{
    const int n = frame.n_atoms();
    if (n <= 0 || !frame.atoms.atomic_number)
    {
        throw std::invalid_argument(std::string("cuda::scf::") + method +
                                    ": device frame has no atoms or no species column; " +
                                    atom_field_how_to("atomic_number"));
    }
    numbers.resize(static_cast<std::size_t>(n));
    auto* const s = static_cast<cudaStream_t>(stream);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(numbers.data(), frame.atoms.atomic_number, n * sizeof(int), cudaMemcpyDeviceToHost, s));
    ATV_CUDA_CHECK(cudaStreamSynchronize(s));
}

} // namespace ATV::cuda::scf::internal
