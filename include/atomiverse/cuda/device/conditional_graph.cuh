/// @file cuda/device/conditional_graph.cuh
/// @brief What HIP graphs cannot record: conditional nodes and cooperative kernels.
///
/// The names and arguments are those of the CUDA runtime, so that a method
/// records its loops once for both vendors. A graph with such nodes is cut at
/// each of them into plain graphs, which a launch submits in order. At a
/// conditional node it waits, on a condition variable, for the flag that a body
/// kernel wrote: one wait for each pass of a loop. The stream itself is never
/// synchronized. A cooperative kernel is submitted between two parts.
#pragma once

#ifdef ATV_GPU_HIP
#include <cstddef>
#include <functional>
#include <hip/hip_runtime.h>

/// @brief Device address of the flag of one conditional node.
using cudaGraphConditionalHandle = unsigned long long;

enum cudaGraphConditionalNodeType
{
    cudaGraphCondTypeIf,
    cudaGraphCondTypeWhile
};

inline constexpr int cudaGraphNodeTypeConditional = 13;
inline constexpr unsigned cudaGraphCondAssignDefault = 1;

struct cudaConditionalNodeParams
{
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalNodeType type;
    unsigned size;           ///< Number of bodies, always 1.
    hipGraph_t* phGraph_out; ///< The empty body, filled in by `cudaGraphAddNode`.
};

struct cudaGraphNodeParams
{
    int type;
    cudaConditionalNodeParams conditional;
};

/// @brief Set the flag from a kernel: another pass (WHILE) or the body (IF) when nonzero.
__device__ inline void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned value)
{
    *reinterpret_cast<volatile unsigned*>(handle) = value;
}

hipError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* handle, hipGraph_t graph, unsigned initial,
                                            unsigned flags);
/// @brief Add a conditional node; the only node type this function takes.
hipError_t cudaGraphAddNode(hipGraphNode_t* node, hipGraph_t graph, const hipGraphNode_t* dependencies,
                            const void* edges, std::size_t count, cudaGraphNodeParams* params);
hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags);
hipError_t cudaGraphLaunch(hipGraphExec_t exec, hipStream_t stream);
hipError_t cudaGraphUpload(hipGraphExec_t exec, hipStream_t stream);
hipError_t cudaGraphExecDestroy(hipGraphExec_t exec);
hipError_t cudaGraphDestroy(hipGraph_t graph);

namespace ATV::cuda::graph_capture
{
/// @brief Submit work now, or at this place of every replay when the stream records.
///
/// HIP runs a cooperative kernel at once and leaves it out of the graph.
hipError_t submit_or_record(hipStream_t stream, std::function<hipError_t(hipStream_t)> submit);
} // namespace ATV::cuda::graph_capture
#endif
