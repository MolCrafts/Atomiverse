/// @file cuda/device/conditional_graph.cu
/// @brief Cut graphs at the nodes HIP cannot record and run the parts.
#include "atomiverse/cuda/device/conditional_graph.cuh"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace
{
// Raised inside this file only; every entry point returns the code.
struct Failure
{
    hipError_t code;
};
void check(hipError_t code)
{
    if (code != hipSuccess)
        throw Failure{code};
}
template <class Work>
hipError_t guarded(Work&& work)
{
    try
    {
        work();
    }
    catch (const Failure& failure)
    {
        return failure.code;
    }
    return hipSuccess;
}

// The device flag of one handle and its pinned copy.
struct Flag
{
    unsigned* device = nullptr;
    unsigned* host = nullptr;
    unsigned initial = 0;
    bool assign = false;

    Flag() = default;
    Flag(const Flag&) = delete;
    Flag& operator=(const Flag&) = delete;
    ~Flag()
    {
        hipFree(device);
        hipHostFree(host);
    }
};
using Flags = std::vector<std::shared_ptr<Flag>>;

using Submit = std::function<hipError_t(hipStream_t)>;

// An empty node stands for the work: a body with its flag, or one submission.
struct Cut
{
    hipGraphNode_t node;
    std::shared_ptr<Flag> flag;
    cudaGraphConditionalNodeType type;
    std::unique_ptr<hipGraph_t> body;
    Submit submit;
};

// What HIP does not know about a graph.
struct Extension
{
    Flags flags;
    std::vector<Cut> cuts;
};

struct Program
{
    struct Step
    {
        std::shared_ptr<Flag> flag;
        cudaGraphConditionalNodeType type;
        std::unique_ptr<Program> body;
        Submit submit;
    };
    // Part i runs before step i; a null part has no nodes.
    std::vector<hipGraph_t> graphs; // the cut copies
    std::vector<hipGraphExec_t> parts;
    std::vector<Step> steps;
    Flags flags; // of this graph and of all its bodies

    Program() = default;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    ~Program()
    {
        for (auto* part : parts)
            if (part)
                hipGraphExecDestroy(part);
        for (auto* graph : graphs)
            hipGraphDestroy(graph);
    }
};

std::mutex registry;
std::unordered_map<hipGraph_t, Extension> extensions;
std::unordered_map<hipGraphExec_t, std::unique_ptr<Program>> programs;

std::vector<hipGraphNode_t> nodes_of(hipGraph_t graph)
{
    std::size_t count = 0;
    check(hipGraphGetNodes(graph, nullptr, &count));
    std::vector<hipGraphNode_t> nodes(count);
    if (count)
        check(hipGraphGetNodes(graph, nodes.data(), &count));
    return nodes;
}

std::unordered_set<hipGraphNode_t> descendants(hipGraphNode_t root)
{
    std::unordered_set<hipGraphNode_t> found;
    std::vector<hipGraphNode_t> open{root};
    while (!open.empty())
    {
        auto* const node = open.back();
        open.pop_back();
        std::size_t count = 0;
        check(hipGraphNodeGetDependentNodes(node, nullptr, &count));
        std::vector<hipGraphNode_t> next(count);
        if (count)
            check(hipGraphNodeGetDependentNodes(node, next.data(), &count));
        for (auto* child : next)
            if (found.insert(child).second)
                open.push_back(child);
    }
    return found;
}

std::unique_ptr<Program> compile(hipGraph_t graph, unsigned long long flags)
{
    auto program = std::make_unique<Program>();
    const auto entry = extensions.find(graph);
    const std::size_t cuts = entry == extensions.end() ? 0 : entry->second.cuts.size();
    const auto nodes = nodes_of(graph);
    // The part of a node is the number of cuts before it.
    std::unordered_map<hipGraphNode_t, std::size_t> part;
    for (auto* node : nodes)
        part[node] = 0;
    std::unordered_set<hipGraphNode_t> markers;
    for (std::size_t i = 0; i < cuts; ++i)
    {
        auto* const marker = entry->second.cuts[i].node;
        markers.insert(marker);
        for (auto* node : descendants(marker))
            ++part[node];
    }
    std::vector<const Cut*> order(cuts);
    for (std::size_t i = 0; i < cuts; ++i)
    {
        const auto& cut = entry->second.cuts[i];
        auto& place = order[part[cut.node]];
        if (place) // two cuts without an order between them
            throw Failure{hipErrorNotSupported};
        place = &cut;
    }
    for (std::size_t i = 0; i <= cuts; ++i)
    {
        const bool empty = std::none_of(nodes.begin(), nodes.end(),
                                        [&](auto* node) { return part[node] == i && !markers.count(node); });
        if (empty)
        {
            program->parts.push_back(nullptr);
        }
        else if (!cuts)
        {
            hipGraphExec_t exec = nullptr;
            check(hipGraphInstantiateWithFlags(&exec, graph, flags));
            program->parts.push_back(exec);
        }
        else
        {
            hipGraph_t copy = nullptr;
            check(hipGraphClone(&copy, graph));
            program->graphs.push_back(copy);
            for (auto* node : nodes)
            {
                if (part[node] == i && !markers.count(node))
                    continue;
                hipGraphNode_t cloned = nullptr;
                check(hipGraphNodeFindInClone(&cloned, node, copy));
                check(hipGraphDestroyNode(cloned));
            }
            hipGraphExec_t exec = nullptr;
            check(hipGraphInstantiateWithFlags(&exec, copy, flags));
            program->parts.push_back(exec);
        }
        if (i == cuts)
            break;
        if (order[i]->submit)
        {
            program->steps.push_back({nullptr, cudaGraphCondTypeIf, nullptr, order[i]->submit});
            continue;
        }
        auto body = compile(*order[i]->body, flags);
        program->flags.insert(program->flags.end(), body->flags.begin(), body->flags.end());
        program->steps.push_back({order[i]->flag, order[i]->type, std::move(body), nullptr});
    }
    if (cuts)
        program->flags.insert(program->flags.end(), entry->second.flags.begin(), entry->second.flags.end());
    return program;
}

struct Arrival
{
    std::mutex mutex;
    std::condition_variable ready;
    bool arrived = false;
};

bool read(const Flag& flag, hipStream_t stream)
{
    Arrival arrival;
    check(hipMemcpyAsync(flag.host, flag.device, sizeof(unsigned), hipMemcpyDeviceToHost, stream));
    check(hipLaunchHostFunc(
        stream,
        [](void* data) {
            auto& self = *static_cast<Arrival*>(data);
            const std::lock_guard lock(self.mutex);
            self.arrived = true;
            self.ready.notify_one();
        },
        &arrival));
    std::unique_lock lock(arrival.mutex);
    // A failed stream skips its callbacks: look at it only when the flag is late.
    while (!arrival.ready.wait_for(lock, std::chrono::seconds(1), [&] { return arrival.arrived; }))
    {
        const auto status = hipStreamQuery(stream);
        if (status != hipErrorNotReady)
            check(status);
    }
    return *flag.host != 0;
}

void run(const Program& program, hipStream_t stream)
{
    for (std::size_t i = 0; i < program.parts.size(); ++i)
    {
        if (program.parts[i])
            check(hipGraphLaunch(program.parts[i], stream));
        if (i == program.steps.size())
            break;
        const auto& step = program.steps[i];
        if (step.submit)
        {
            check(step.submit(stream));
            continue;
        }
        while (read(*step.flag, stream))
        {
            run(*step.body, stream);
            if (step.type == cudaGraphCondTypeIf)
                break;
        }
    }
}

const Program* find(hipGraphExec_t exec)
{
    const std::lock_guard lock(registry);
    const auto entry = programs.find(exec);
    return entry == programs.end() ? nullptr : entry->second.get();
}

void forget(hipGraph_t graph)
{
    const auto entry = extensions.find(graph);
    if (entry != extensions.end())
    {
        auto extension = std::move(entry->second);
        extensions.erase(entry);
        for (const auto& cut : extension.cuts)
            if (cut.body)
                forget(*cut.body);
    }
    check(hipGraphDestroy(graph));
}
} // namespace

hipError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* handle, hipGraph_t graph, unsigned initial,
                                            unsigned flags)
{
    return guarded([&] {
        auto flag = std::make_shared<Flag>();
        flag->initial = initial;
        flag->assign = (flags & cudaGraphCondAssignDefault) != 0;
        // Callers create handles while they record; only the relaxed mode lets them allocate.
        hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
        check(hipThreadExchangeStreamCaptureMode(&mode));
        const auto device = hipMalloc(reinterpret_cast<void**>(&flag->device), sizeof(unsigned));
        const auto host = hipHostMalloc(reinterpret_cast<void**>(&flag->host), sizeof(unsigned), 0);
        check(hipThreadExchangeStreamCaptureMode(&mode));
        check(device);
        check(host);
        *handle = reinterpret_cast<cudaGraphConditionalHandle>(flag->device);
        const std::lock_guard lock(registry);
        extensions[graph].flags.push_back(std::move(flag));
    });
}

hipError_t cudaGraphAddNode(hipGraphNode_t* node, hipGraph_t graph, const hipGraphNode_t* dependencies,
                            const void* /*edges*/, std::size_t count, cudaGraphNodeParams* params)
{
    return guarded([&] {
        auto& conditional = params->conditional;
        if (params->type != cudaGraphNodeTypeConditional || conditional.size != 1)
            throw Failure{hipErrorNotSupported};
        const std::lock_guard lock(registry);
        auto& extension = extensions[graph];
        const auto flag = std::find_if(extension.flags.begin(), extension.flags.end(), [&](const auto& candidate) {
            return reinterpret_cast<cudaGraphConditionalHandle>(candidate->device) == conditional.handle;
        });
        if (flag == extension.flags.end())
            throw Failure{hipErrorInvalidValue};
        auto body = std::make_unique<hipGraph_t>();
        check(hipGraphCreate(body.get(), 0));
        const auto status = hipGraphAddEmptyNode(node, graph, dependencies, count);
        if (status != hipSuccess)
        {
            hipGraphDestroy(*body);
            throw Failure{status};
        }
        conditional.phGraph_out = body.get();
        extension.cuts.push_back({*node, *flag, conditional.type, std::move(body), nullptr});
    });
}

hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags)
{
    return guarded([&] {
        const std::lock_guard lock(registry);
        const auto entry = extensions.find(graph);
        if (entry == extensions.end() || entry->second.cuts.empty())
        {
            check(hipGraphInstantiateWithFlags(exec, graph, flags));
            return;
        }
        auto program = compile(graph, flags);
        *exec = reinterpret_cast<hipGraphExec_t>(program.get());
        programs.emplace(*exec, std::move(program));
    });
}

hipError_t cudaGraphLaunch(hipGraphExec_t exec, hipStream_t stream)
{
    const auto* program = find(exec);
    if (!program)
        return hipGraphLaunch(exec, stream);
    return guarded([&] {
        for (const auto& flag : program->flags)
            if (flag->assign)
                check(hipMemsetD32Async(flag->device, static_cast<int>(flag->initial), 1, stream));
        run(*program, stream);
    });
}

hipError_t cudaGraphUpload(hipGraphExec_t exec, hipStream_t stream)
{
    // The parts of a cut graph upload at their first launch.
    return find(exec) ? hipSuccess : hipGraphUpload(exec, stream);
}

hipError_t cudaGraphExecDestroy(hipGraphExec_t exec)
{
    {
        const std::lock_guard lock(registry);
        if (programs.erase(exec))
            return hipSuccess;
    }
    return hipGraphExecDestroy(exec);
}

hipError_t cudaGraphDestroy(hipGraph_t graph)
{
    return guarded([&] {
        const std::lock_guard lock(registry);
        forget(graph);
    });
}

hipError_t ATV::cuda::graph_capture::submit_or_record(hipStream_t stream, Submit submit)
{
    return guarded([&] {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        hipGraph_t graph = nullptr;
        const hipGraphNode_t* tails = nullptr;
        std::size_t count = 0;
        check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &tails, &count));
        if (status != hipStreamCaptureStatusActive)
        {
            check(submit(stream));
            return;
        }
        hipGraphNode_t node = nullptr;
        check(hipGraphAddEmptyNode(&node, graph, tails, count));
        check(hipStreamUpdateCaptureDependencies(stream, &node, 1, hipStreamSetCaptureDependencies));
        const std::lock_guard lock(registry);
        extensions[graph].cuts.push_back({node, nullptr, cudaGraphCondTypeIf, nullptr, std::move(submit)});
    });
}
