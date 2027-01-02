/// @file cuda/device/graph_ring.cuh
/// @brief Several executable instances of one CUDA graph, launched in turn.
///
/// A launch of an executable graph is ordered behind the previous launch of
/// the same instance. Some drivers also make the host call wait for that
/// launch to retire, which keeps the host at most one step ahead. Rotating over a few instances of the
/// same graph keeps the stream order (all launches go to one stream) while the host runs ahead.
/// A graph with conditional nodes cannot be instantiated twice; `build()`
/// captures one graph per slot for those, and keeps each slot's graph alive
/// so its nodes stay addressable for exec updates (`EventRing::arm`).
#pragma once

#include "atomiverse/cuda/device/error.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda
{

class GraphRing
{
  public:
    static constexpr int kDepth = 3;

    GraphRing() = default;
    GraphRing(const GraphRing&) = delete;
    GraphRing& operator=(const GraphRing&) = delete;
    GraphRing(GraphRing&& o) noexcept { *this = static_cast<GraphRing&&>(o); }
    GraphRing& operator=(GraphRing&& o) noexcept
    {
        if (this != &o)
        {
            reset();
            for (int i = 0; i < kDepth; ++i)
            {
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
    void instantiate(cudaGraph_t graph)
    {
        reset();
        for (auto& exec : exec_)
        {
            const cudaError_t e = cudaGraphInstantiate(&exec, graph, 0);
            if (e != cudaSuccess)
            {
                exec = nullptr;
                reset();
                cuda::throw_error(e, "GraphRing: instantiate");
            }
        }
    }

    /// @brief Instantiate every slot from its own graph, built by
    ///        `make(slot)` once per slot. Graphs with conditional nodes may be
    ///        instantiated only once, so each slot needs a fresh capture. The
    ///        ring keeps each slot's graph until `reset()`.
    /// @param flags `cudaGraphInstantiate*` flags of every slot.
    template <typename Make>
    void build(Make&& make, unsigned flags = 0)
    {
        reset();
        for (int i = 0; i < kDepth; ++i)
        {
            graph_[i] = make(i);
            const cudaError_t e = cudaGraphInstantiate(&exec_[i], graph_[i], flags);
            if (e != cudaSuccess)
            {
                exec_[i] = nullptr;
                reset();
                cuda::throw_error(e, "GraphRing: instantiate");
            }
        }
    }

    [[nodiscard]] bool ready() const noexcept { return exec_[0] != nullptr; }

    /// @brief Slot the next `launch()` uses.
    [[nodiscard]] int next() const noexcept { return next_; }
    /// @brief Executable graph of a slot (null before `build`).
    [[nodiscard]] cudaGraphExec_t exec(int slot) const noexcept { return exec_[slot]; }

    /// @brief Launch the next instance on `stream`.
    cudaError_t launch(cudaStream_t stream)
    {
        const cudaError_t e = cudaGraphLaunch(exec_[next_], stream);
        next_ = (next_ + 1) % kDepth;
        return e;
    }

    void reset() noexcept
    {
        for (auto& exec : exec_)
        {
            if (exec)
            {
                cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
        }
        for (auto& graph : graph_)
        {
            if (graph)
            {
                cudaGraphDestroy(graph);
                graph = nullptr;
            }
        }
        next_ = 0;
    }

  private:
    cudaGraphExec_t exec_[kDepth] = {};
    cudaGraph_t graph_[kDepth] = {}; ///< kept by `build` (null otherwise)
    int next_ = 0;
};

namespace graph_capture
{

inline void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        cuda::throw_error(e, std::string("graph capture: ") + what);
}

/// @brief True while `stream` records into a graph (a step segment).
inline bool active(cudaStream_t stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &status), "status");
    return status == cudaStreamCaptureStatusActive;
}

#ifndef ATV_GPU_HIP
// Snapshot the dependencies before a private branch. Rewind to that
// frontier to capture independent work, then require both branches.
class Fork
{
  public:
    explicit Fork(cudaStream_t stream) : stream_(stream)
    {
        cudaStreamCaptureStatus status{};
        cudaGraph_t graph{};
        const cudaGraphNode_t* deps{};
        std::size_t count{};
        check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &count), "capture info");
        if (count)
            nodes_.assign(deps, deps + count);
    }

    template <class Body>
    void join(Body&& body)
    {
        Fork branch(stream_);
        check(cudaStreamUpdateCaptureDependencies(stream_, nodes_.data(), nullptr, nodes_.size(),
                                                  cudaStreamSetCaptureDependencies),
              "fork");
        body();
        // A branch without work still ends at the frontier, which every
        // other branch follows anyway.
        std::erase_if(branch.nodes_,
                      [&](cudaGraphNode_t node) { return std::ranges::find(nodes_, node) != nodes_.end(); });
        if (branch.nodes_.empty())
            return;
        check(cudaStreamUpdateCaptureDependencies(stream_, branch.nodes_.data(), nullptr, branch.nodes_.size(),
                                                  cudaStreamAddCaptureDependencies),
              "join");
    }

  private:
    cudaStream_t stream_;
    std::vector<cudaGraphNode_t> nodes_;
};

/// @brief Highest stream priority of the current device; lower numbers go
///        first. Zero, the default priority, if the device has only one.
inline int highest_priority()
{
    int least = 0;
    int greatest = 0;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "priority range");
    return greatest < 0 ? greatest : 0;
}

/// @brief Give every kernel that `body` captures on `stream` a priority, those
///        of libraries included. It counts only in graphs instantiated with
///        `cudaGraphInstantiateFlagUseNodePriority`. Zero changes nothing.
template <class Body>
void prioritize(cudaStream_t stream, int priority, Body&& body)
{
    if (priority == 0)
    {
        body();
        return;
    }
    cudaGraph_t graph{};
    cudaStreamCaptureStatus status{};
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr), "capture info");
    auto nodes = [&] {
        std::size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count), "node count");
        std::vector<cudaGraphNode_t> all(count);
        if (count)
            check(cudaGraphGetNodes(graph, all.data(), &count), "nodes");
        std::ranges::sort(all);
        return all;
    };
    const auto before = nodes();
    body();
    for (auto* node : nodes())
    {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type), "node type");
        if (type != cudaGraphNodeTypeKernel || std::ranges::binary_search(before, node))
            continue;
        cudaLaunchAttributeValue value{};
        value.priority = priority;
        check(cudaGraphKernelNodeSetAttribute(node, cudaLaunchAttributePriority, &value), "kernel priority");
    }
}
#endif

/// @brief Make `node` the only tail of the capture on `stream`.
inline void set_tail(cudaStream_t stream, cudaGraphNode_t node)
{
    check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies),
          "update dependencies");
}

/// @brief Embed a prebuilt graph into the capture on `stream` as a child
///        node, so a component with its own graph joins the step graph
///        instead of costing a separate launch.
inline void splice(cudaStream_t stream, cudaGraph_t child)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &count), "capture info");
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddChildGraphNode(&node, graph, deps, count, child), "child node");
    set_tail(stream, node);
}

/// @brief Append `gate(handle)` and a conditional node to the capture on `stream`;
///        `body(side, handle)` records the conditional body on the idle `side`
///        stream. The gate kernel sets the handle on the device.
template <typename Gate, typename Body>
void splice_conditional(cudaStream_t stream, cudaStream_t side, cudaGraphConditionalNodeType type, Gate&& gate,
                        Body&& body)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &count), "capture info");
    cudaGraphConditionalHandle handle = 0;
    check(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault), "conditional handle");
    gate(handle);
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &count), "capture info");
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = type;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddNode(&node, graph, deps, nullptr, count, &params), "conditional node");
    set_tail(stream, node);
    check(cudaStreamBeginCaptureToGraph(side, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                        cudaStreamCaptureModeThreadLocal),
          "capture body");
    try
    {
        body(side, handle);
    }
    catch (...)
    {
        cudaGraph_t discard = nullptr;
        cudaStreamEndCapture(side, &discard);
        throw;
    }
    cudaGraph_t captured = nullptr;
    check(cudaStreamEndCapture(side, &captured), "end body");
}

} // namespace graph_capture

} // namespace ATV::cuda
