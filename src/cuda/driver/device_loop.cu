/// @file cuda/driver/device_loop.cu
/// @brief cuda::DeviceLoop: WHILE-node graph of one driver iteration.
#include "atomiverse/cuda/driver/device_loop.cuh"

#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"

#include <stdexcept>
#include <utility>

namespace ATV {
namespace cuda {
namespace {

/// Bound of the criteria one loop composes (one bit each in a mask).
constexpr int kMaxCriteria = 64;

__global__ void loop_open_k(LoopControl* control, int budget) {
    control->verdict = static_cast<int>(Verdict::Continue);
    control->iterations = 0;
    control->budget = budget;
    control->stop = -1;
    control->converged = -1;
    control->invalid = -1;
}

#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
/// The composition of `Driver::poll_criteria_`, on the device.
__global__ void loop_close_k(LoopControl* control, const int* votes, int count,
                             unsigned long long contributes,
                             cudaGraphConditionalHandle handle) {
    bool stop = false, satisfied = contributes != 0;
    int stopper = -1, converger = -1, invalid = -1;
    for (int k = 0; k < count; ++k) {
        const int vote = votes[k];
        if (vote == static_cast<int>(Verdict::Stop)) {
            if (stopper < 0)
                stopper = k;
            stop = true;
        }
        if ((contributes >> k) & 1ull) {
            satisfied &= vote == static_cast<int>(Verdict::Converged);
            if (vote == static_cast<int>(Verdict::Converged) && converger < 0)
                converger = k;
        } else if (vote == static_cast<int>(Verdict::Converged)
                   && invalid < 0) {
            invalid = k;
        }
    }
    // A guard that claims convergence is a contract error: end the loop and
    // let the host report it.
    if (invalid >= 0)
        stop = true;
    const int verdict = stop
                            ? static_cast<int>(Verdict::Stop)
                            : (satisfied ? static_cast<int>(Verdict::Converged)
                                         : static_cast<int>(Verdict::Continue));
    control->verdict = verdict;
    control->stop = stopper;
    control->converged = converger;
    control->invalid = invalid;
    const int done = control->iterations + 1;
    control->iterations = done;
    cudaGraphSetConditional(handle,
                            verdict == static_cast<int>(Verdict::Continue)
                                && done < control->budget);
}
#endif

} // namespace

DeviceLoop::DeviceLoop(DeviceLoop&& o) noexcept { *this = std::move(o); }

DeviceLoop& DeviceLoop::operator=(DeviceLoop&& o) noexcept {
    if (this != &o) {
        reset();
        std::swap(control_, o.control_);
        std::swap(host_, o.host_);
        std::swap(votes_, o.votes_);
        std::swap(votes_capacity_, o.votes_capacity_);
        std::swap(graph_, o.graph_);
        std::swap(exec_, o.exec_);
        std::swap(key_, o.key_);
    }
    return *this;
}

DeviceLoop::~DeviceLoop() { reset(); }

void DeviceLoop::release_graph_() noexcept {
    if (exec_)
        cudaGraphExecDestroy(exec_);
    if (graph_)
        cudaGraphDestroy(graph_);
    exec_ = nullptr;
    graph_ = nullptr;
    key_.clear();
}

void DeviceLoop::reset() noexcept {
    release_graph_();
    cudaFree(control_);
    cudaFree(votes_);
    if (host_)
        cudaFreeHost(host_);
    control_ = nullptr;
    votes_ = nullptr;
    host_ = nullptr;
    votes_capacity_ = 0;
}

void DeviceLoop::launch(cudaStream_t stream,
                        const std::vector<std::uintptr_t>& key, int budget,
                        const std::vector<bool>& contributes,
                        const std::function<void()>& body) {
#if defined(ATV_GPU_HIP) || CUDART_VERSION < 12040
    (void)stream;
    (void)key;
    (void)budget;
    (void)contributes;
    (void)body;
    throw std::runtime_error(
        "device-decided loops need CUDA 12.4 conditional graph nodes");
#else
    const int count = static_cast<int>(contributes.size());
    if (budget < 1)
        throw std::invalid_argument("device loop requires a positive budget");
    if (count < 1 || count > kMaxCriteria)
        throw std::invalid_argument(
            "device loop requires between 1 and 64 criteria");
    if (!exec_ || key != key_ || votes_capacity_ < count) {
        // A capture boundary (first solve, rebuilt plan or workspace): the
        // words and the graph are (re)made before the solve, never in it.
        release_graph_();
        if (!control_) {
            ATV_CUDA_CHECK(device_malloc(&control_, sizeof(LoopControl)));
            ATV_CUDA_CHECK(cudaMallocHost(&host_, sizeof(LoopControl)));
        }
        if (votes_capacity_ < count) {
            cudaFree(votes_);
            votes_ = nullptr;
            votes_capacity_ = 0;
            ATV_CUDA_CHECK(device_malloc(&votes_, count * sizeof(int)));
            votes_capacity_ = count;
        }
        unsigned long long mask = 0;
        for (int k = 0; k < count; ++k)
            if (contributes[static_cast<std::size_t>(k)])
                mask |= 1ull << k;
        ATV_CUDA_CHECK(cudaGraphCreate(&graph_, 0));
        cudaGraphConditionalHandle handle;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &handle, graph_, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&node, graph_, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        try {
            body();
            loop_close_k<<<1, 1, 0, stream>>>(control_, votes_, count, mask,
                                              handle);
            ATV_CUDA_CHECK(cudaGetLastError());
        } catch (...) {
            cudaGraph_t discard = nullptr;
            cudaStreamEndCapture(stream, &discard);
            release_graph_();
            throw;
        }
        cudaGraph_t captured = nullptr;
        const cudaError_t ended = cudaStreamEndCapture(stream, &captured);
        if (ended != cudaSuccess) {
            release_graph_();
            ATV_CUDA_CHECK(ended);
        }
        const cudaError_t made = cudaGraphInstantiate(&exec_, graph_, 0);
        if (made != cudaSuccess) {
            exec_ = nullptr;
            release_graph_();
            ATV_CUDA_CHECK(made);
        }
        key_ = key;
    }
    loop_open_k<<<1, 1, 0, stream>>>(control_, budget);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
#endif
}

void DeviceLoop::enqueue_retrieve(cudaStream_t stream) {
    if (!control_)
        throw std::logic_error("device loop retrieved before its launch");
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, control_, sizeof(LoopControl),
                                   cudaMemcpyDeviceToHost, stream));
}

} // namespace cuda
} // namespace ATV
