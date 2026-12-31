#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/montecarlo/kmc.h"
#include "atomiverse/cuda/montecarlo/mc.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/curand_kernel.h>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thrust/device_vector.h>
#include <thrust/scan.h>

namespace ATV::cuda::mc
{
namespace
{
using thrust::device_vector;
using thrust::raw_pointer_cast;
constexpr int chunk = 256;
constexpr int threads = 256;
struct Channels
{
    const int *rows, *dest;
    const std::int64_t *ids, *labels;
    const double* prefix;
};
struct Lanes
{
    int* state;
    double *time, *wait;
    std::int64_t* id;
    BigInt* done;
    const std::uint64_t* offset;
    int* status;
};

// One Philox block per completed event. Midpoints of 52-bit bins exclude
// both endpoints even after rounding to double.
__device__ double uniform_open(unsigned hi, unsigned lo)
{
    return (static_cast<double>((static_cast<unsigned long long>(hi) << 20) | (lo >> 12)) + 0.5) * 0x1p-52;
}

__global__ void evolve(Channels g, Lanes a, int n, unsigned long long seed, BigInt steps, int* active,
                       KMC::Record* trace)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || a.status[i])
        return;
    int s = a.state[i];
    double t = a.time[i];
    BigInt done = a.done[i];
    int last = -1;
    double last_wait = 0;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, i, 4 * (a.offset[i] + done), &rng);
    for (BigInt k = 0; k < steps; ++k)
    {
        int lo = g.rows[s];
        int hi = g.rows[s + 1];
        if (lo == hi)
        {
            a.status[i] = 1;
            break;
        }
        double total = g.prefix[hi - 1];
        if (!isfinite(total))
        {
            a.status[i] = 2;
            break;
        }
        uint4 r = curand4(&rng);
        double target = fmin(uniform_open(r.x, r.y) * total, nextafter(total, 0.0));
        while (lo < hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (g.prefix[mid] <= target)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        double w = -log(uniform_open(r.z, r.w)) / total;
        double next = t + w;
        if (!isfinite(next) || next <= t)
        {
            a.status[i] = 3;
            break;
        }
        t = next;
        s = g.dest[lo];
        last = lo;
        last_wait = w;
        ++done;
        if (trace)
            trace[k] = {g.ids[lo], g.labels[s], w, t};
    }
    if (last >= 0)
    {
        a.id[i] = g.ids[last];
        a.wait[i] = last_wait;
    }
    a.state[i] = s;
    a.time[i] = t;
    a.done[i] = done;
    if (!a.status[i] && g.rows[s] != g.rows[s + 1])
        atomicAdd(active, 1);
}

// Stream order protects the pinned slot until its callback returns.
struct Publication
{
    int active;
    KMC::Record records[chunk];
};
using sampling::Phase;

struct Batch final : Component
{
    Channels channels;
    Lanes lanes;
    int n;
    std::uint64_t seed;
    int* live;
    KMC::Record* trace;
    BigInt steps = 0;

    Batch(Channels graph, Lanes data, int size, std::uint64_t key, int* active, KMC::Record* records)
        : channels(graph), lanes(data), n(size), seed(key), live(active), trace(records)
    {
    }

    [[nodiscard]] std::string name() const override { return "kmc_events"; }
    void launch(const LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        ATV_CUDA_CHECK(cudaMemsetAsync(live, 0, sizeof(int), stream));
        evolve<<<1 + (n - 1) / threads, threads, 0, stream>>>(channels, lanes, n, seed, steps, live, trace);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

struct Window final : Component
{
    const Batch& batch;
    std::mutex mutex;
    std::condition_variable ready;
    int pending = 0;
    bool stopped = false;
    Publication* host = nullptr;
    std::vector<KMC::Record>* history;
    size_t delivered = 0;
    Window(const Batch& events, std::vector<KMC::Record>* out) : batch(events), history(out) {}
    [[nodiscard]] std::string name() const override { return "kmc_progress"; }
    void build(const BuildContext& /*ctx*/) override { ATV_CUDA_CHECK(cudaMallocHost(&host, sizeof(Publication))); }
    void destroy(const DestroyContext& /*ctx*/) override { cudaFreeHost(host); }

    bool admit()
    {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return pending < 2; });
        if (stopped)
            return false;
        ++pending;
        return true;
    }
    void launch(const LaunchContext& ctx) override
    {
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(&host->active, batch.live, sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (history)
        {
            ATV_CUDA_CHECK(cudaMemcpyAsync(host->records, batch.trace, batch.steps * sizeof(KMC::Record),
                                           cudaMemcpyDeviceToHost, stream));
        }
        ATV_CUDA_CHECK(cudaLaunchHostFunc(stream, Window::publish, this));
    }
    static void publish(void* data) noexcept
    {
        auto& w = *static_cast<Window*>(data);
        if (w.history)
        {
            size_t count = std::min<size_t>(chunk, w.history->size() - w.delivered);
            std::copy_n(w.host->records, count, w.history->data() + w.delivered);
            w.delivered += count;
        }
        std::scoped_lock lock(w.mutex);
        w.stopped |= w.host->active == 0;
        --w.pending;
        w.ready.notify_one();
    }
};

// Kinetic sampling has no atom or force stages. Its resident data are the
// ensemble lanes, so load the sampling plan without materializing geometry.
class KineticLoop final : public Driver<Phase>
{
    void validate_components() const override
    {
        if (mounted().size() != 2)
            throw std::logic_error("KMC requires event and progress stages");
    }

  public:
    void run(Batch& batch, Window& window, BigInt remaining)
    {
        on(Phase::propose).add_ref(batch);
        on(Phase::end_of_step).add_ref(window);
        build();
        DispatchGuard guard{*this};
        backend_ = std::make_unique<Backend>();
        backend_->init();
        backend_->load(plan());
        backend_->build_components();
        for (BigInt i = 0; remaining > 0 && window.admit(); ++i)
        {
            batch.steps = std::min<BigInt>(remaining, chunk);
            remaining -= batch.steps;
            backend_->execute_phases(i, slot_of(Phase::propose), slot_of(Phase::end_of_step) + 1);
        }
        backend_->sync();
        backend_->destroy_components();
    }
};
} // namespace
struct KMC::Graph
{
    std::unordered_map<std::int64_t, int> index;
    device_vector<int> rows, dest;
    device_vector<std::int64_t> ids, labels;
    std::vector<std::int64_t> original;
    device_vector<double> prefix;
};
KMC::KMC(std::uint64_t seed) : seed_(seed) {}
KMC::~KMC() = default;

void KMC::set_event(const cpu::mc::StateTransitions& event)
{
    if (!offsets_.empty())
        throw std::logic_error("Configure KMC before running");
    auto graph = std::make_unique<Graph>();
    auto& g = *graph;
    if (event.states_.size() > INT_MAX)
        throw std::length_error("Too many KMC states");
    std::vector<std::int64_t> labels(event.states_.begin(), event.states_.end());
    std::vector<std::int64_t> ids;
    for (size_t i = 0; i < labels.size(); ++i)
        g.index.emplace(labels[i], static_cast<int>(i));
    std::vector<int> rows{0};
    std::vector<int> dest;
    std::vector<int> source;
    std::vector<double> rate;
    for (auto label : labels)
    {
        auto it = event.outgoing_.find(label);
        // StateTransitions already validates every edge. Dropping disabled
        // rows before the parallel scan preserves original IDs and empty rows.
        if (it != event.outgoing_.end())
        {
            for (auto edge : it->second)
            {
                if (edge.rate == 0)
                    continue;
                if (rate.size() == INT_MAX)
                    throw std::length_error("Too many KMC edges");
                source.push_back(g.index.at(label));
                dest.push_back(g.index.at(edge.destination));
                ids.push_back(edge.id);
                rate.push_back(edge.rate);
            }
        }
        rows.push_back(static_cast<int>(rate.size()));
    }
    g.labels = labels;
    g.original = std::move(labels);
    g.ids = ids;
    g.rows = rows;
    g.dest = dest;
    g.prefix = rate;
    device_vector<int> keys(source);
    thrust::inclusive_scan_by_key(keys.begin(), keys.end(), g.prefix.begin(), g.prefix.begin());
    graph_ = std::move(graph);
}
void KMC::set_selector(const cpu::mc::LinearEventSelector& /*unused*/)
{
    if (!offsets_.empty())
        throw std::logic_error("Configure KMC before running");
    direct_ = true;
}
BigInt KMC::run(cpu::Frame& frame, BigInt n_events, std::vector<Record>* history)
{
    return advance({&frame, 1}, n_events, history).front();
}
std::vector<BigInt> KMC::run_ensemble(std::span<cpu::Frame> frames, BigInt n_events)
{
    return advance(frames, n_events, nullptr);
}
std::vector<BigInt> KMC::advance(std::span<cpu::Frame> frames, BigInt budget, std::vector<Record>* history)
{
    using namespace ATV::cpu::mc;
    if (!graph_ || !direct_)
        throw std::runtime_error("KMC requires set_event and set_selector");
    if (budget < 0 || frames.empty() || frames.size() > INT_MAX ||
        (!offsets_.empty() && offsets_.size() != frames.size()))
        throw std::invalid_argument("KMC requires a nonnegative budget and fixed nonempty ensemble");
    auto& g = *graph_;
    const int n = static_cast<int>(frames.size());
    std::vector<int> state(n);
    std::vector<int> status(n);
    std::vector<double> time(n);
    std::vector<double> wait(n);
    std::vector<std::int64_t> id(n);
    std::vector<BigInt> done(n);
    for (int i = 0; i < n; ++i)
    {
        auto& m = frames[i].meta;
        if (!m.contains(kKineticState.key))
            throw std::invalid_argument("Set integer Frame.meta['kmc_state']");
        auto it = g.index.find(m.get(kKineticState));
        if (it == g.index.end())
            throw std::invalid_argument("unknown kmc_state");
        state[i] = it->second;
        time[i] = cpu::mc::internal::initial_clock(frames[i]);
    }
    offsets_.resize(n);
    if (history)
        history->resize(budget);
    device_vector<int> states(state);
    device_vector<int> flags(n);
    device_vector<int> active(1);
    device_vector<double> times(time);
    device_vector<double> waits(n);
    device_vector<std::int64_t> ids(n);
    device_vector<BigInt> counts(n);
    device_vector<std::uint64_t> offsets(offsets_);
    device_vector<Record> trace(history ? chunk : 0);
    Channels channels{raw_pointer_cast(g.rows.data()), raw_pointer_cast(g.dest.data()), raw_pointer_cast(g.ids.data()),
                      raw_pointer_cast(g.labels.data()), raw_pointer_cast(g.prefix.data())};
    Lanes lanes{raw_pointer_cast(states.data()), raw_pointer_cast(times.data()),  raw_pointer_cast(waits.data()),
                raw_pointer_cast(ids.data()),    raw_pointer_cast(counts.data()), raw_pointer_cast(offsets.data()),
                raw_pointer_cast(flags.data())};
    Batch batch(channels, lanes, n, seed_, raw_pointer_cast(active.data()), raw_pointer_cast(trace.data()));
    Window window(batch, history);
    KineticLoop{}.run(batch, window, budget);
    thrust::copy(states.begin(), states.end(), state.begin());
    thrust::copy(flags.begin(), flags.end(), status.begin());
    thrust::copy(times.begin(), times.end(), time.begin());
    thrust::copy(waits.begin(), waits.end(), wait.begin());
    thrust::copy(ids.begin(), ids.end(), id.begin());
    thrust::copy(counts.begin(), counts.end(), done.begin());
    const auto& labels = g.original;
    for (int code : status)
    {
        if (code > 1)
        {
            throw std::overflow_error(code == 2 ? "KMC total event rate is not finite"
                                                : "KMC time cannot represent the next event");
        }
    }
    for (int i = 0; i < n; ++i)
    {
        auto& m = frames[i].meta;
        offsets_[i] += done[i];
        m.upsert_serializable(kKineticTime.key, time[i]);
        if (!done[i])
            continue;
        m.set(kKineticState, labels[state[i]]);
        m.upsert_serializable(kKineticEventId.key, id[i]);
        m.upsert_serializable(kKineticWaitingTime.key, wait[i]);
        m.upsert_serializable(kKineticHasDisplacement.key, false);
        m.upsert_serializable(kKineticDisplacement.key, MetaF64x3{});
    }
    if (history)
        history->resize(done.front());
    return done;
}
} // namespace ATV::cuda::mc
