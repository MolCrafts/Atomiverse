#pragma once
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#ifndef ATV_GPU_HIP
namespace ATV::cuda::semiempirical::internal {
namespace {
__global__ void continue_scf(const NddoMetrics* metrics, int cap,
                             cudaGraphConditionalHandle loop) {
    cudaGraphSetConditional(loop, !metrics->failed && !metrics->converged
                                      && metrics->iterations < cap);
}

// The closed-shell schedule is fixed by the concrete method. Its stage
// kernels read only workspace addresses (including cached pair integrals).
// release() drops the executable before changing any of those addresses.
template <class Step>
void launch_scf(NddoWorkspace& work, cudaStream_t stream, int cap, Step step) {
    auto& exec = work.closed_exec;
    if (exec
        && (work.captured_stream != stream || work.captured_cap != cap
            || work.captured_density != work.criterion.density_tol
            || work.captured_energy != work.criterion.energy_tol)) {
        ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
    if (!exec) {
        struct Graph {
            cudaGraph_t handle = nullptr;
            ~Graph() {
                if (handle)
                    cudaGraphDestroy(handle);
            }
        } owner;
        auto& graph = owner.handle;
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle loop;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &loop, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = loop;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured = nullptr;
        try {
            step();
            work.criterion.judge_spins(stream);
            continue_scf<<<1, 1, 0, stream>>>(work.metrics, cap, loop);
            ATV_CUDA_CHECK(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

        work.captured_stream = stream;
        work.captured_cap = cap;
        work.captured_density = work.criterion.density_tol;
        work.captured_energy = work.criterion.energy_tol;
    }
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    // Spin density planes rotate on commit, invalidating their addresses.
    if (work.unpaired) {
        ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}
} // namespace
} // namespace ATV::cuda::semiempirical::internal
#endif
