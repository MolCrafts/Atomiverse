/// @file tests/cuda/device/test_event_ring.cu
/// @brief Unit tests of cuda/device/event_ring.cuh: the class `EventRing`
///        (eager intervals, non-blocking harvest, overflow, graph event
///        nodes, device and host-known counters) and the class
///        `ProfileScope`.

#include <gtest/gtest.h>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstdint>

#include "atomiverse/core/profile.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"

using namespace ATV;

namespace
{

/// Spins until the host sets `*flag` (host-mapped memory).
__global__ void wait_flag_k(const volatile int* flag)
{
    while (*flag == 0)
    {
    }
}

/// A short, measurable amount of device work.
__global__ void busy_k(unsigned long long cycles)
{
    const long long t0 = clock64();
    while (static_cast<unsigned long long>(clock64() - t0) < cycles)
    {
    }
}

__global__ void add_k(unsigned long long* counter, unsigned long long n)
{
    if (counter)
        atomicAdd(counter, n);
}

/// A stream, a profile with one component site, and a ring bound to it.
struct Fixture
{
    cudaStream_t stream = nullptr;
    Profile profile{"cuda", "cuda_event"};
    SiteId site = kNoSite;
    explicit Fixture(ProfileLevel level = ProfileLevel::components)
    {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        profile.set_level(level);
        site = profile.register_site(ProfileKey{"md", "force", ProfileCategory::pair, "probe", ""});
    }
    ~Fixture() { cudaStreamDestroy(stream); }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
};

/// Host-mapped int the device spins on.
struct Flag
{
    int* host = nullptr;
    int* device = nullptr;
    Flag()
    {
        ATV_CUDA_CHECK(cudaHostAlloc(&host, sizeof(int), cudaHostAllocMapped));
        *host = 0;
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
    }
    ~Flag() { cudaFreeHost(host); }
    Flag(const Flag&) = delete;
    Flag& operator=(const Flag&) = delete;
    void release() const { *reinterpret_cast<volatile int*>(host) = 1; }
};

} // namespace

TEST(EventRing, HarvestAllRecordsElapsed)
{
    Fixture f;
    cuda::EventRing ring(8);
    ring.init(f.profile);
    const auto t = ring.begin(f.stream, f.site);
    busy_k<<<1, 1, 0, f.stream>>>(100000);
    ring.end(t, f.stream);
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_all();
    EXPECT_EQ(f.profile.stat(f.site).calls, 1u);
    EXPECT_GT(f.profile.stat(f.site).total_s, 0.0);
    EXPECT_EQ(ring.pending(), 0u);
    EXPECT_EQ(f.profile.dropped_samples(), 0u);
}

TEST(EventRing, HarvestReadyLeavesPendingSample)
{
    Fixture f;
    Flag flag;
    cuda::EventRing ring(8);
    ring.init(f.profile);
    const auto t = ring.begin(f.stream, f.site);
    wait_flag_k<<<1, 1, 0, f.stream>>>(flag.device);
    ring.end(t, f.stream);
    ring.harvest_ready(); // the kernel still spins: nothing is ready
    EXPECT_EQ(f.profile.stat(f.site).calls, 0u);
    EXPECT_EQ(ring.pending(), 1u);
    flag.release();
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_ready();
    EXPECT_EQ(f.profile.stat(f.site).calls, 1u);
    EXPECT_EQ(ring.pending(), 0u);
}

TEST(EventRing, HarvestAllDropsIntervalLeftOpen)
{
    Fixture f;
    cuda::EventRing ring(4);
    ring.init(f.profile);
    ring.begin(f.stream, f.site); // never ended (an error path)
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_all();
    EXPECT_EQ(f.profile.stat(f.site).calls, 0u);
    EXPECT_EQ(f.profile.dropped_samples(), 1u);
    EXPECT_EQ(ring.pending(), 0u);
}

TEST(EventRing, BeginDropsSampleWhenFull)
{
    Fixture f;
    Flag flag;
    cuda::EventRing ring(2);
    ring.init(f.profile);
    wait_flag_k<<<1, 1, 0, f.stream>>>(flag.device); // nothing completes
    for (int i = 0; i < 3; ++i)
    {
        const auto t = ring.begin(f.stream, f.site);
        ring.end(t, f.stream);
    }
    EXPECT_EQ(f.profile.dropped_samples(), 1u);
    EXPECT_EQ(ring.pending(), 2u);
    flag.release();
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_all();
    EXPECT_EQ(f.profile.stat(f.site).calls, 2u);
}

TEST(EventRing, BeginDropsUnknownSite)
{
    Fixture f;
    cuda::EventRing ring(2);
    ring.init(f.profile);
    EXPECT_EQ(ring.begin(f.stream, kNoSite), cuda::EventRing::kNoTicket);
    EXPECT_EQ(f.profile.dropped_samples(), 1u);
}

TEST(EventRing, HarvestReadyTracesOffsetsFromOrigin)
{
    Fixture f(ProfileLevel::trace);
    cuda::EventRing ring(4);
    ring.init(f.profile);
    ring.mark_origin(f.stream);
    busy_k<<<1, 1, 0, f.stream>>>(20000);
    const auto t = ring.begin(f.stream, f.site, 1);
    busy_k<<<1, 1, 0, f.stream>>>(20000);
    ring.end(t, f.stream);
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_ready();
    ASSERT_EQ(f.profile.trace_events().size(), 1u);
    const TraceEvent& e = f.profile.trace_events()[0];
    EXPECT_EQ(e.site, f.site);
    EXPECT_EQ(e.stream, 1);
    EXPECT_GT(e.t0_ns, 0);
    EXPECT_GT(e.t1_ns, e.t0_ns);
}

TEST(EventRing, EndCaptureResolvesEventRecordNodes)
{
    Fixture f;
    cuda::EventRing ring(8);
    ring.init(f.profile);
    cuda::GraphBrackets brackets;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
    ring.begin_capture(brackets);
    const auto t = ring.begin(f.stream, f.site);
    busy_k<<<1, 1, 0, f.stream>>>(1000);
    ring.end(t, f.stream);
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph));
    ring.end_capture(graph);
    ASSERT_EQ(brackets.brackets().size(), 1u);
    EXPECT_NE(brackets.brackets()[0].start, nullptr);
    EXPECT_NE(brackets.brackets()[0].stop, nullptr);
    EXPECT_EQ(brackets.brackets()[0].site, f.site);
    EXPECT_EQ(ring.pending(), 0u); // capture records nothing eagerly
    cudaGraphDestroy(graph);
}

TEST(EventRing, ArmTimesEveryGraphReplay)
{
    Fixture f;
    cuda::EventRing ring(64);
    ring.init(f.profile);
    cuda::GraphBrackets brackets;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
    ring.begin_capture(brackets);
    const auto t = ring.begin(f.stream, f.site);
    busy_k<<<1, 1, 0, f.stream>>>(20000);
    ring.end(t, f.stream);
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph));
    ring.end_capture(graph);
    cudaGraphExec_t exec = nullptr;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    // Back-to-back replays of one instance: each owns its ring events, so
    // none overwrites a sample of an earlier replay still in flight.
    constexpr int kReplays = 20;
    for (int i = 0; i < kReplays; ++i)
    {
        ring.arm(brackets, exec);
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, f.stream));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_all();
    EXPECT_EQ(f.profile.stat(f.site).calls, static_cast<std::uint64_t>(kReplays));
    EXPECT_GT(f.profile.stat(f.site).min_s, 0.0);
    EXPECT_EQ(f.profile.dropped_samples(), 0u);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}

TEST(EventRing, CountAddsToRunningSiteAndEveryCapturedReplay)
{
    Fixture f;
    cuda::EventRing ring(8);
    ring.count(Metric::bytes_d2h, 4); // inactive ring: nothing
    ring.init(f.profile);
    ring.count(Metric::bytes_d2h, 4); // no site running: nothing
    f.profile.set_active(f.site);
    ring.count(Metric::bytes_d2h, 8); // eager: added at once
    cuda::GraphBrackets brackets;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
    ring.begin_capture(brackets);
    busy_k<<<1, 1, 0, f.stream>>>(10);
    ring.count(Metric::bytes_d2h, 16); // captured: added per replay
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(f.stream, &graph));
    ring.end_capture(graph);
    f.profile.set_active(kNoSite);
    const auto bytes = [&] { return f.profile.metrics(f.site)[static_cast<std::size_t>(Metric::bytes_d2h)]; };
    EXPECT_EQ(bytes(), 8u);
    cudaGraphExec_t exec = nullptr;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 3; ++i)
    {
        ring.arm(brackets, exec);
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, f.stream));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    EXPECT_EQ(bytes(), 8u + 3u * 16u);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
}

TEST(EventRing, CollectCountersFoldsDeviceCounts)
{
    Fixture f;
    cuda::EventRing ring(2);
    unsigned long long* none = ring.counter(f.site, Metric::neighbor_rebuilds);
    EXPECT_EQ(none, nullptr); // inactive ring: no block
    ring.init(f.profile);
    unsigned long long* c = ring.counter(f.site, Metric::neighbor_rebuilds);
    ASSERT_NE(c, nullptr);
    add_k<<<1, 1, 0, f.stream>>>(c, 2);
    add_k<<<1, 1, 0, f.stream>>>(c, 1);
    ring.collect_counters(f.stream);
    ring.collect_counters(f.stream); // the block was zeroed: adds nothing
    EXPECT_EQ(f.profile.metrics(f.site)[static_cast<std::size_t>(Metric::neighbor_rebuilds)], 3u);
}

TEST(ProfileScope, ConstructorRecordsOnContextStream)
{
    Fixture f(ProfileLevel::scopes);
    cuda::EventRing ring(8);
    ring.init(f.profile);
    ring.set_stream(f.stream);
    f.profile.set_active(f.site);
    {
        ATV_PROFILE_SCOPE_ON(&ring, "test_event_ring/scope");
        busy_k<<<1, 1, 0, f.stream>>>(1000);
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(f.stream));
    ring.harvest_all();
    ASSERT_EQ(f.profile.size(), 2u);
    const auto scope = static_cast<SiteId>(1);
    EXPECT_TRUE(f.profile.is_scope(scope));
    EXPECT_EQ(f.profile.key(scope).path(), "md/force/probe/test_event_ring/scope");
    EXPECT_EQ(f.profile.stat(scope).calls, 1u);
}

TEST(ProfileScope, ConstructorRecordsNothingBelowScopes)
{
    Fixture f(ProfileLevel::components);
    cuda::EventRing ring(8);
    ring.init(f.profile);
    ring.set_stream(f.stream);
    f.profile.set_active(f.site);
    {
        ATV_PROFILE_SCOPE_ON(&ring, "test_event_ring/quiet");
    }
    {
        ATV_PROFILE_SCOPE_ON(static_cast<cuda::EventRing*>(nullptr), "test_event_ring/null");
    }
    EXPECT_EQ(f.profile.size(), 1u);
    EXPECT_EQ(ring.pending(), 0u);
}
