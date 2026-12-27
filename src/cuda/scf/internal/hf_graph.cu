/// @file cuda/scf/internal/hf_graph.cu
/// @brief One initial update followed by a device-controlled SCF loop.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/scf/internal/hf_graph.cuh"
#include <stdexcept>

namespace ATV::cuda::scf::internal {
namespace {
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
struct Replay {
    cudaStream_t body{}, branch{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~Replay() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (branch)
            cudaStreamDestroy(branch);
        if (body)
            cudaStreamDestroy(body);
    }
};

__global__ void choose_mix(const HfProgress* state, int variant,
                           cudaGraphConditionalHandle gate) {
    cudaGraphSetConditional(gate, state->polish ? variant == 0
                                                : variant == state->variant);
}

__global__ void advance_cycle(HfProgress* state, const int* candidate,
                              HfAcceptance criterion, int cap,
                              cudaGraphConditionalHandle loop) {
    state->decision = criterion.judge(state->polish, *candidate, state->info);
    state->advance(*candidate);
    cudaGraphSetConditional(loop, state->count < cap
                                      && state->decision.result()
                                             == Verdict::Continue);
}
#endif

} // namespace

void HfGraph::mix(const SolverContext& ctx, SCFWorkspace& ws, DIISMixer& mixer,
                  DIISMixer* partner, SCFWorkspace* other) {
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
    if (mix_branch) {
        // Capture in push order. Variant zero is the unshifted polish.
        // Variants 8..15 overwrite slots 7,0,...,6 of a full history.
        auto body = static_cast<cudaStream_t>(ctx.stream);
        for (int variant = 0; variant <= HfProgress::last_variant; ++variant) {
            graph_capture::splice_conditional(
                body, static_cast<cudaStream_t>(mix_branch),
                cudaGraphCondTypeIf,
                [&](cudaGraphConditionalHandle gate) {
                    choose_mix<<<1, 1, 0, body>>>(progress, variant, gate);
                },
                [&](cudaStream_t branch, cudaGraphConditionalHandle) {
                    SolverContext mix{branch, ctx.frame,
                                      variant ? variant : ctx.step,
                                      blas_workspace};
                    if (variant) {
                        mixer.step(mix, ws, partner, other);
                    } else {
                        mixer.canonicalize(mix, ws);
                        if (partner)
                            partner->canonicalize(mix, *other);
                    }
                });
        }
        return;
    }
#endif
    mixer.step(ctx, ws, partner, other);
}

HfProgress HfGraph::replay(void*& stream, SCFWorkspace& ws,
                           const std::function<void(int)>& dispatch,
                           HfAcceptance criterion, int cap) {
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
    if (cap <= 0)
        throw std::invalid_argument("CUDA HF requires positive max_iter");
    auto cu = static_cast<cudaStream_t>(stream);
    ATV_CUDA_CHECK(
        cuda::device_malloc(&blas_workspace, SolverContext::blas_bytes));
    ATV_CUDA_CHECK(cuda::device_malloc(&progress, sizeof(HfProgress)));
    Replay capture;
    ATV_CUDA_CHECK(
        cudaStreamCreateWithFlags(&capture.body, cudaStreamNonBlocking));
    ATV_CUDA_CHECK(
        cudaStreamCreateWithFlags(&capture.branch, cudaStreamNonBlocking));
    HfProgress result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(progress, &result, sizeof(result),
                                   cudaMemcpyHostToDevice, cu));
    ATV_CUDA_CHECK(
        cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal));
    try {
        dispatch(0);
        graph_capture::splice_conditional(
            cu, capture.body, cudaGraphCondTypeWhile,
            [&](cudaGraphConditionalHandle loop) {
                advance_cycle<<<1, 1, 0, cu>>>(progress, ws.d_converged,
                                               criterion, cap, loop);
            },
            [&](cudaStream_t body, cudaGraphConditionalHandle loop) {
                mix_branch = capture.branch;
                stream = body;
                dispatch(1);
                stream = cu;
                mix_branch = nullptr;
                advance_cycle<<<1, 1, 0, body>>>(progress, ws.d_converged,
                                                 criterion, cap, loop);
            });
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        stream = cu;
        mix_branch = nullptr;
        cudaStreamEndCapture(cu, &capture.graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(cu, &capture.graph));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&capture.exec, capture.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(capture.exec, cu));
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, progress, sizeof(result),
                                   cudaMemcpyDeviceToHost, cu));
    ATV_CUDA_CHECK(cudaStreamSynchronize(cu));
    ws.iteration = result.count - 1;
    ws.converged = result.decision.result() == Verdict::Converged;
    return result;
#else
    throw std::runtime_error("HF requires CUDA 12.4 conditional graphs");
#endif
}

void HfGraph::destroy() {
    cudaFree(blas_workspace);
    blas_workspace = nullptr;
    cudaFree(progress);
    progress = nullptr;
}
} // namespace ATV::cuda::scf::internal
