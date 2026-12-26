/// @file cuda/device/graph_ring.cuh
/// @brief Several executable instances of one CUDA graph, launched in turn.
///
/// A launch of an executable graph is ordered behind the previous launch of
/// the same instance. Some drivers also make the host call wait for that
/// launch to retire, which keeps the host at most one step ahead -- a host
/// synchronization by another name (iron law 10). Rotating over a few
/// instances of the same graph keeps the stream order (all launches go to one
/// stream) while the host runs ahead. (Measured on an RTX 5090, driver
/// 590.48, CUDA 13.0: the call does not wait; 300 back-to-back launches of a
/// 3-instance ring were all enqueued before the first one retired.)
/// A graph with conditional nodes cannot be instantiated twice; `build()`
/// captures one graph per slot for those, and keeps each slot's graph alive
/// so its nodes stay addressable for exec updates (`EventRing::arm`).
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {

class GraphRing {
  public:
    static constexpr int kDepth = 3;

    GraphRing() = default;
    GraphRing(const GraphRing&) = delete;
    GraphRing& operator=(const GraphRing&) = delete;
    GraphRing(GraphRing&& o) noexcept { *this = static_cast<GraphRing&&>(o); }
    GraphRing& operator=(GraphRing&& o) noexcept {
        if (this != &o) {
            reset();
            for (int i = 0; i < kDepth; ++i) {
                exec_[i] = o.exec_[i];
                o.exec_[i] = nullptr;
                graph_[i] = o.graph_[i];
                o.graph_[i] = nullptr;
            }
            next_ = o.next_;
        }
        return *this;
    }
    ~GraphRing() { reset(); }

    /// @brief Instantiate every slot from `graph` (the caller keeps it).
    void instantiate(cudaGraph_t graph) {
        reset();
        for (auto& exec : exec_) {
            const cudaError_t e = cudaGraphInstantiate(&exec, graph, 0);
            if (e != cudaSuccess) {
                exec = nullptr;
                reset();
                throw std::runtime_error(std::string("GraphRing: instantiate: ")
                                         + cudaGetErrorString(e));
            }
        }
    }

    /// @brief Instantiate every slot from its own graph, built by
    ///        `make(slot)` once per slot. Graphs with conditional nodes may be
    ///        instantiated only once, so each slot needs a fresh capture. The
    ///        ring keeps each slot's graph until `reset()`.
    template <typename Make>
    void build(Make&& make) {
        reset();
        for (int i = 0; i < kDepth; ++i) {
            graph_[i] = make(i);
            const cudaError_t e = cudaGraphInstantiate(&exec_[i], graph_[i], 0);
            if (e != cudaSuccess) {
                exec_[i] = nullptr;
                reset();
                throw std::runtime_error(std::string("GraphRing: instantiate: ")
                                         + cudaGetErrorString(e));
            }
        }
    }

    bool ready() const noexcept { return exec_[0] != nullptr; }

    /// @brief Slot the next `launch()` uses.
    int next() const noexcept { return next_; }
    /// @brief Executable graph of a slot (null before `build`).
    cudaGraphExec_t exec(int slot) const noexcept { return exec_[slot]; }

    /// @brief Launch the next instance on `stream`.
    cudaError_t launch(cudaStream_t stream) {
        const cudaError_t e = cudaGraphLaunch(exec_[next_], stream);
        next_ = (next_ + 1) % kDepth;
        return e;
    }

    void reset() noexcept {
        for (auto& exec : exec_)
            if (exec) {
                cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
        for (auto& graph : graph_)
            if (graph) {
                cudaGraphDestroy(graph);
                graph = nullptr;
            }
        next_ = 0;
    }

  private:
    cudaGraphExec_t exec_[kDepth] = {};
    cudaGraph_t graph_[kDepth] = {}; ///< kept by `build` (null otherwise)
    int next_ = 0;
};

namespace graph_capture {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("graph capture: ") + what + ": "
                                 + cudaGetErrorString(e));
}

/// @brief True while `stream` records into a graph (a step segment).
inline bool active(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &status), "status");
    return status == cudaStreamCaptureStatusActive;
}

/// @brief Make `node` the only tail of the capture on `stream`.
inline void set_tail(cudaStream_t stream, cudaGraphNode_t node) {
#ifdef ATV_GPU_HIP
    check(cudaStreamUpdateCaptureDependencies(stream, &node, 1,
                                              cudaStreamSetCaptureDependencies),
          "update dependencies");
#else
    check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1,
                                              cudaStreamSetCaptureDependencies),
          "update dependencies");
#endif
}

/// @brief Embed a prebuilt graph into the capture on `stream` as a child
///        node, so a component with its own graph joins the step graph
///        instead of costing a separate launch.
inline void splice(cudaStream_t stream, cudaGraph_t child) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t count = 0;
#ifdef ATV_GPU_HIP
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps,
                                   &count),
          "capture info");
#else
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps,
                                   nullptr, &count),
          "capture info");
#endif
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddChildGraphNode(&node, graph, deps, count, child),
          "child node");
    set_tail(stream, node);
}

#ifndef ATV_GPU_HIP
/// @brief Append `gate(handle)` and a conditional node to the capture on `stream`;
///        `body(side, handle)` records the conditional body on the idle `side`
///        stream. The gate kernel sets the handle on the device.
template <typename Gate, typename Body>
void splice_conditional(cudaStream_t stream, cudaStream_t side,
                        cudaGraphConditionalNodeType type, Gate&& gate,
                        Body&& body) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps,
                                   nullptr, &count),
          "capture info");
    cudaGraphConditionalHandle handle;
    check(cudaGraphConditionalHandleCreate(&handle, graph, 0,
                                           cudaGraphCondAssignDefault),
          "conditional handle");
    gate(handle);
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps,
                                   nullptr, &count),
          "capture info");
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = type;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddNode(&node, graph, deps, nullptr, count, &params),
          "conditional node");
    set_tail(stream, node);
    check(cudaStreamBeginCaptureToGraph(side, params.conditional.phGraph_out[0],
                                        nullptr, nullptr, 0,
                                        cudaStreamCaptureModeThreadLocal),
          "capture body");
    try {
        body(side, handle);
    } catch (...) {
        cudaGraph_t discard = nullptr;
        cudaStreamEndCapture(side, &discard);
        throw;
    }
    cudaGraph_t captured = nullptr;
    check(cudaStreamEndCapture(side, &captured), "end body");
}

#endif

} // namespace graph_capture

} // namespace cuda
} // namespace ATV
