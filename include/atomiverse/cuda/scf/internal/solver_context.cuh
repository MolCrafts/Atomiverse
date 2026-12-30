/// @file cuda/scf/internal/solver_context.cuh
/// @brief SolverContext — the CUDA SCF inner solver's private execution
/// context. CUDA-free header.
///
/// The inner solver sees a CUDA stream and the device frame only, not the component-layer contexts with
/// their workflow state (pair lists, exclusions, outer status).
#pragma once

#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV::cuda::scf::internal
{

/// @brief Minimal execution context threaded through the SCF step helpers.
struct SolverContext
{
    void* stream;       ///< CUDA stream (cudaStream_t, opaque to keep the
                        ///< header CUDA-free; cast in .cu files).
    cuda::Frame& frame; ///< Device-resident system state.
    int step;           ///< SCF iteration index (0 for build/destroy).
};

} // namespace ATV::cuda::scf::internal
