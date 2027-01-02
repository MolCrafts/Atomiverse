#include "atomiverse/cuda/device/compat/cooperative_groups.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/device/conditional_graph.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include <gtest/gtest.h>
#include <vector>
namespace
{
using namespace ATV;

__global__ void add(int* value, int amount) { *value += amount; }
// Another pass while the count is below the end.
__global__ void count_to(int* count, int end, cudaGraphConditionalHandle again)
{
    cudaGraphSetConditional(again, static_cast<unsigned>(++*count < end));
}
__global__ void when_even(const int* count, cudaGraphConditionalHandle handle)
{
    cudaGraphSetConditional(handle, static_cast<unsigned>(*count % 2 == 0));
}

// Every thread adds one, in a round that all blocks finish before the next.
__global__ void add_in_rounds(int* sum, int* seen, int rounds)
{
    auto grid = cooperative_groups::this_grid();
    for (int round = 0; round < rounds; ++round)
    {
        atomicAdd(sum, 1);
        grid.sync();
        if (grid.thread_rank() == 0)
            *seen += static_cast<int>(*sum % grid.size() == 0);
        grid.sync();
    }
}

class ConditionalGraph : public ::testing::Test
{
  public:
    void SetUp() override
    {
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        ATV_CUDA_CHECK(cudaMalloc(&data, 3 * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(data, 0, 3 * sizeof(int)));
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
    }
    void TearDown() override
    {
        if (exec)
            cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(data);
        cudaStreamDestroy(side);
        cudaStreamDestroy(stream);
    }
    void begin(cudaGraph_t target, const cudaGraphNode_t* after = nullptr) const
    {
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, target, after, nullptr, after ? 1 : 0,
                                                     cudaStreamCaptureModeThreadLocal));
    }
    void end() const
    {
        cudaGraph_t captured = nullptr;
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    }
    void expect(int count, int even, int around) const
    {
        int host[3];
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ATV_CUDA_CHECK(cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost));
        EXPECT_EQ(host[0], count);
        EXPECT_EQ(host[1], even);
        EXPECT_EQ(host[2], around);
    }
    cudaStream_t stream{};
    cudaStream_t side{};
    int* data = nullptr; // passes, even passes, work around the loop
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
};

#ifndef ATV_GPU_HIP
__global__ void combine(int* data) { data[2] = data[0] + data[1]; }

TEST_F(ConditionalGraph, ForkJoinsBothBranchesBeforeSharedWrites)
{
    begin(graph);
    add<<<1, 1, 0, stream>>>(data, 1);
    ATV::cuda::graph_capture::Fork branch(stream);
    add<<<1, 1, 0, stream>>>(data, 2);
    branch.join([&] { add<<<1, 1, 0, stream>>>(data + 1, 4); });

    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    EXPECT_EQ(count, 2u);
    combine<<<1, 1, 0, stream>>>(data);
    end();
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(3, 4, 7);
}
#endif

TEST_F(ConditionalGraph, GraphLaunchRunsLoopWithNestedBranchBetweenPlainWork)
{
    cudaGraphConditionalHandle again = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&again, graph, 1, cudaGraphCondAssignDefault));
    begin(graph);
    add<<<1, 1, 0, stream>>>(data + 2, 1);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    const std::vector<cudaGraphNode_t> before(tails, tails + count);
    end();
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = again;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t loop = nullptr;
    ATV_CUDA_CHECK(cudaGraphAddNode(&loop, graph, before.data(), nullptr, before.size(), &params));
    begin(params.conditional.phGraph_out[0]);
    count_to<<<1, 1, 0, stream>>>(data, 5, again);
    ATV::cuda::graph_capture::splice_conditional(
        stream, side, cudaGraphCondTypeIf,
        [&](cudaGraphConditionalHandle gate) { when_even<<<1, 1, 0, stream>>>(data, gate); },
        [&](cudaStream_t lane, cudaGraphConditionalHandle) { add<<<1, 1, 0, lane>>>(data + 1, 1); });
    end();
    begin(graph, &loop);
    add<<<1, 1, 0, stream>>>(data + 2, 10);
    end();
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(5, 2, 11);
    // The default value starts the loop again; the count is already past its end.
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(6, 3, 22);
}

TEST_F(ConditionalGraph, GraphLaunchReplaysCooperativeKernelInItsPlace)
{
    begin(graph);
    add<<<1, 1, 0, stream>>>(data, 64);
    int* sum = data;
    int* seen = data + 1;
    int rounds = 3;
    void* args[] = {&sum, &seen, &rounds};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(add_in_rounds, 2, 32, args, 0, stream));
    rounds = 0; // a replay uses the value of the launch
    add<<<1, 1, 0, stream>>>(data + 2, 1);
    end();
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    expect(0, 0, 0);
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(256, 3, 1);
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(512, 6, 2);
}

TEST_F(ConditionalGraph, GraphLaunchSkipsBodyOfUnsetHandle)
{
    cudaGraphConditionalHandle never = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&never, graph, 0, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = never;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t loop = nullptr;
    ATV_CUDA_CHECK(cudaGraphAddNode(&loop, graph, nullptr, nullptr, 0, &params));
    begin(params.conditional.phGraph_out[0]);
    add<<<1, 1, 0, stream>>>(data, 1);
    end();
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    expect(0, 0, 0);
}
} // namespace
