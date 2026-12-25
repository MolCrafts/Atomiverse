/// @file cuda/device/event_ring.cu
/// @brief cuda::EventRing and cuda::ProfileScope: CUDA-event intervals
///        harvested without host waits. @see cuda/device/event_ring.cuh

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"

#include <stdexcept>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"

namespace ATV {
namespace cuda {

namespace {

constexpr std::size_t kCounterSlots =
    Profile::kMaxSites * static_cast<std::size_t>(Metric::kCount);

std::int64_t to_ns(float ms) noexcept {
    return static_cast<std::int64_t>(static_cast<double>(ms) * 1.0e6);
}

} // namespace

EventRing::EventRing(std::size_t capacity)
    : entries_(capacity), names_(Profile::kMaxSites, nvtx::String{}),
      named_(Profile::kMaxSites, 0) {
    if (capacity == 0 || capacity >= kCaptureBit)
        throw std::invalid_argument("EventRing: capacity must be in [1, 2^31)");
}

EventRing::~EventRing() { shutdown(); }

void EventRing::init(Profile& profile) {
    if (profile_ == &profile)
        return;
    shutdown();
    try {
        start_.assign(entries_.size(), nullptr);
        stop_.assign(entries_.size(), nullptr);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            ATV_CUDA_CHECK(cudaEventCreate(&start_[i]));
            ATV_CUDA_CHECK(cudaEventCreate(&stop_[i]));
        }
        ATV_CUDA_CHECK(cudaEventCreate(&origin_));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(
            &counters_, kCounterSlots * sizeof(unsigned long long)));
        ATV_CUDA_CHECK(cudaMemset(counters_, 0,
                                  kCounterSlots * sizeof(unsigned long long)));
        ATV_CUDA_CHECK(cudaMallocHost(
            &counters_host_, kCounterSlots * sizeof(unsigned long long)));
    } catch (...) {
        shutdown();
        throw;
    }
    profile_ = &profile;
}

void EventRing::shutdown() noexcept {
    for (cudaEvent_t& e : start_)
        if (e)
            cudaEventDestroy(e);
    for (cudaEvent_t& e : stop_)
        if (e)
            cudaEventDestroy(e);
    start_.clear();
    stop_.clear();
    for (cudaEvent_t& e : marks_)
        if (e)
            cudaEventDestroy(e);
    marks_.clear();
    marks_used_ = 0;
    if (origin_)
        cudaEventDestroy(origin_);
    origin_ = nullptr;
    origin_recorded_ = false;
    if (counters_)
        cudaFree(counters_);
    counters_ = nullptr;
    if (counters_host_)
        cudaFreeHost(counters_host_);
    counters_host_ = nullptr;
    head_ = count_ = 0;
    capture_ = nullptr;
    profile_ = nullptr;
}

void EventRing::mark_origin(cudaStream_t stream) {
    if (!profile_)
        return;
    ATV_CUDA_CHECK(cudaEventRecord(origin_, stream));
    origin_recorded_ = true;
}

EventRing::Ticket EventRing::begin(cudaStream_t stream, SiteId site,
                                   std::uint8_t lane) {
    if (!profile_)
        return kNoTicket;
    if (site == kNoSite || site >= profile_->size()) {
        profile_->drop();
        return kNoTicket;
    }
    if (capture_) {
        const cudaEvent_t mark = mark_();
        ATV_CUDA_CHECK(
            cudaEventRecordWithFlags(mark, stream, cudaEventRecordExternal));
        GraphBrackets::Bracket b;
        b.site = site;
        b.start_mark = mark;
        capture_->brackets_.push_back(b);
        return kCaptureBit
               | static_cast<Ticket>(capture_->brackets_.size() - 1);
    }
    // Work a component captures into a graph of its own cannot be bracketed
    // by plain records (they would join that capture).
    if (graph_capture::active(stream))
        return kNoTicket;
    if (count_ == entries_.size())
        harvest_ready();
    if (count_ == entries_.size()) {
        profile_->drop();
        return kNoTicket;
    }
    const std::size_t slot = (head_ + count_) % entries_.size();
    ATV_CUDA_CHECK(cudaEventRecord(start_[slot], stream));
    entries_[slot] = Entry{site, lane, false, profile_->step()};
    ++count_;
    return static_cast<Ticket>(slot);
}

void EventRing::end(Ticket ticket, cudaStream_t stream) {
    if (ticket == kNoTicket || !profile_)
        return;
    if (ticket & kCaptureBit) {
        const std::size_t i = ticket & ~kCaptureBit;
        if (!capture_ || i >= capture_->brackets_.size())
            return;
        const cudaEvent_t mark = mark_();
        ATV_CUDA_CHECK(
            cudaEventRecordWithFlags(mark, stream, cudaEventRecordExternal));
        capture_->brackets_[i].stop_mark = mark;
        return;
    }
    ATV_CUDA_CHECK(cudaEventRecord(stop_[ticket], stream));
    entries_[ticket].closed = true;
}

void EventRing::record_(std::size_t slot) {
    const Entry& e = entries_[slot];
    float ms = 0.0f;
    ATV_CUDA_CHECK(cudaEventElapsedTime(&ms, start_[slot], stop_[slot]));
    profile_->record(e.site, 1.0e-3 * static_cast<double>(ms));
    if (profile_->level() >= ProfileLevel::trace && origin_recorded_) {
        float t0 = 0.0f;
        float t1 = 0.0f;
        ATV_CUDA_CHECK(cudaEventElapsedTime(&t0, origin_, start_[slot]));
        ATV_CUDA_CHECK(cudaEventElapsedTime(&t1, origin_, stop_[slot]));
        profile_->trace(e.site, e.step, to_ns(t0), to_ns(t1), e.lane);
    }
}

void EventRing::pop_() noexcept {
    head_ = (head_ + 1) % entries_.size();
    --count_;
}

void EventRing::harvest_ready() {
    while (count_ > 0) {
        if (!entries_[head_].closed)
            return;
        const cudaError_t state = cudaEventQuery(stop_[head_]);
        if (state == cudaErrorNotReady)
            return;
        const std::size_t slot = head_;
        // Consume the entry before reporting: a failed read must not be
        // retried (or counted twice) by the next harvest.
        pop_();
        ATV_CUDA_CHECK(state);
        record_(slot);
    }
}

void EventRing::harvest_all() {
    if (!profile_)
        return;
    harvest_ready();
    if (count_ > 0) {
        profile_->drop(count_);
        head_ = count_ = 0;
    }
}

cudaEvent_t EventRing::mark_() {
    if (marks_used_ == marks_.size()) {
        cudaEvent_t e = nullptr;
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        marks_.push_back(e);
    }
    return marks_[marks_used_++];
}

void EventRing::begin_capture(GraphBrackets& into) {
    into.clear();
    marks_used_ = 0;
    capture_ = profile_ ? &into : nullptr;
}

void EventRing::end_capture(cudaGraph_t graph) {
    GraphBrackets* into = capture_;
    capture_ = nullptr;
    if (!into || into->brackets_.empty())
        return;
    std::size_t n = 0;
    ATV_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    ATV_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        ATV_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeEventRecord)
            continue;
        cudaEvent_t event = nullptr;
        ATV_CUDA_CHECK(cudaGraphEventRecordNodeGetEvent(node, &event));
        for (auto& b : into->brackets_) {
            if (event == b.start_mark)
                b.start = node;
            else if (event == b.stop_mark)
                b.stop = node;
        }
    }
}

void EventRing::abort_capture() noexcept {
    if (capture_)
        capture_->clear();
    capture_ = nullptr;
}

void EventRing::arm(const GraphBrackets& brackets, cudaGraphExec_t exec) {
    if (!profile_)
        return;
    for (const auto& c : brackets.counts_)
        profile_->add(c.site, c.metric, c.value);
    if (brackets.brackets_.empty())
        return;
    // Harvest before reserving, never between reservations: a reserved pair
    // still holds its previous (completed) record until this launch.
    if (entries_.size() - count_ < brackets.brackets_.size())
        harvest_ready();
    const BigInt step = profile_->step();
    for (const auto& b : brackets.brackets_) {
        if (!b.start || !b.stop) {
            profile_->drop();
            continue;
        }
        if (count_ == entries_.size()) {
            ATV_CUDA_CHECK(cudaGraphExecEventRecordNodeSetEvent(exec, b.start,
                                                                b.start_mark));
            ATV_CUDA_CHECK(cudaGraphExecEventRecordNodeSetEvent(exec, b.stop,
                                                                b.stop_mark));
            profile_->drop();
            continue;
        }
        const std::size_t slot = (head_ + count_) % entries_.size();
        ATV_CUDA_CHECK(
            cudaGraphExecEventRecordNodeSetEvent(exec, b.start, start_[slot]));
        ATV_CUDA_CHECK(
            cudaGraphExecEventRecordNodeSetEvent(exec, b.stop, stop_[slot]));
        entries_[slot] = Entry{b.site, 0, true, step};
        ++count_;
    }
}

nvtx::String EventRing::name(const Profile& profile, SiteId site) {
    if (site >= names_.size() || site >= profile.size())
        return nvtx::String{};
    if (!named_[site]) {
        names_[site] = nvtx::register_string(profile.key(site).path());
        named_[site] = 1;
    }
    return names_[site];
}

unsigned long long* EventRing::counter(SiteId site,
                                       Metric metric) const noexcept {
    if (!counters_ || site >= Profile::kMaxSites || metric >= Metric::kCount)
        return nullptr;
    return counters_
           + static_cast<std::size_t>(site)
                 * static_cast<std::size_t>(Metric::kCount)
           + static_cast<std::size_t>(metric);
}

unsigned long long* EventRing::counter(Metric metric) const noexcept {
    return profile_ ? counter(profile_->active(), metric) : nullptr;
}

void EventRing::count(Metric metric, std::uint64_t value) {
    if (!profile_ || profile_->active() == kNoSite)
        return;
    if (capture_) // build time: the capture of a step segment
        capture_->counts_.push_back({profile_->active(), metric, value});
    else
        profile_->add(profile_->active(), metric, value);
}

void EventRing::collect_counters(cudaStream_t stream) {
    if (!profile_)
        return;
    const std::size_t bytes = kCounterSlots * sizeof(unsigned long long);
    ATV_CUDA_CHECK(cudaMemcpyAsync(counters_host_, counters_, bytes,
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(counters_, 0, bytes, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::size_t sites = profile_->size();
    constexpr auto kMetrics = static_cast<std::size_t>(Metric::kCount);
    for (std::size_t s = 0; s < sites; ++s)
        for (std::size_t m = 0; m < kMetrics; ++m)
            if (const unsigned long long v = counters_host_[s * kMetrics + m])
                profile_->add(static_cast<SiteId>(s), static_cast<Metric>(m),
                              static_cast<std::uint64_t>(v));
}

ProfileScope::ProfileScope(EventRing* ring, const ProfileSite& site) {
    if (ring == nullptr || ring->profile() == nullptr
        || ring->profile()->level() < ProfileLevel::scopes)
        return;
    Profile& profile = *ring->profile();
    // Outside a component launch (a build-time capture) there is nothing to
    // attribute the scope to; a launch capturing a graph of its own cannot be
    // bracketed by plain records.
    if (profile.active() == kNoSite
        || (!ring->capturing() && graph_capture::active(ring->stream())))
        return;
    const SiteId id = profile.scope_site(profile.active(), site.id());
    if (id == kNoSite)
        return;
    const nvtx::String message = ring->name(profile, id);
    stream_ = ring->stream();
    ticket_ = ring->begin(stream_, id, ring->lane());
    ring_ = ring;
    nvtx::push(message, profile.category(id), profile.step());
    pushed_ = true;
}

ProfileScope::~ProfileScope() {
    if (ring_ == nullptr)
        return;
    try {
        ring_->end(ticket_, stream_);
    } catch (...) {
        // A failed stop record leaves the interval open; harvest_all counts
        // it as dropped. A destructor must not throw.
    }
    if (pushed_)
        nvtx::pop();
}

} // namespace cuda
} // namespace ATV
