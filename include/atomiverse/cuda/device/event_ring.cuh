/// @file cuda/device/event_ring.cuh
/// @brief cuda::EventRing -- CUDA-event intervals collected into an
///        `ATV::Profile` without any host wait in the run loop.
///
/// A preallocated ring of start/stop event pairs. `begin` / `end` only record
/// events (asynchronous). `harvest_ready` walks the pending entries
/// oldest-first with the non-blocking `cudaEventQuery` and stops at the first
/// one still in flight; `harvest_all` runs after the sanctioned end-of-run
/// synchronization (`Backend::retrieve`). A full ring first harvests what is
/// ready, then drops the sample and counts it in
/// `Profile::dropped_samples` -- it never waits (iron law 10).
///
/// Graph replay is timed by event-record nodes: while a step segment is
/// captured, `begin` / `end` record placeholder events with
/// `cudaEventRecordExternal`, which become event-record nodes of that graph
/// instance (`GraphBrackets`). Before each launch `arm` re-points those nodes
/// at fresh ring events (`cudaGraphExecEventRecordNodeSetEvent`, a host-side
/// exec update that affects only later launches), so every replay owns its
/// own events and is harvested like an eager launch.
///
/// The ring also owns the NVTX message of every profile site and the device
/// counter block (`Metric` per site, updated with `atomicAdd`, fetched once
/// at retrieve). CUDA-dependent, internal header -- only included by `.cu`
/// translation units. @see docs/developer/profiling.md
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/cuda/device/nvtx.cuh"

namespace ATV
{
namespace cuda
{

/// @brief The event-record nodes one captured graph instance carries: one
///        start/stop pair per timed launch or scope in the graph.
class GraphBrackets
{
  public:
    /// @brief One timed interval of the graph.
    struct Bracket
    {
        SiteId site = kNoSite;            ///< profile site of the interval
        cudaEvent_t start_mark = nullptr; ///< placeholder event (capture)
        cudaEvent_t stop_mark = nullptr;  ///< placeholder event (capture)
        cudaGraphNode_t start = nullptr;  ///< event-record node, or null
        cudaGraphNode_t stop = nullptr;   ///< event-record node, or null
    };
    /// @brief The brackets in capture order.
    /// @return Brackets.
    [[nodiscard]] const std::vector<Bracket>& brackets() const noexcept { return brackets_; }
    /// @brief One host-known counter of the graph, added on every replay.
    struct Count
    {
        SiteId site = kNoSite;            ///< site the work belongs to
        Metric metric = Metric::launches; ///< counter
        std::uint64_t value = 0;          ///< amount per replay
    };
    /// @brief The counters in capture order.
    /// @return Counts.
    [[nodiscard]] const std::vector<Count>& counts() const noexcept { return counts_; }
    /// @brief Forget every bracket and counter (the graph is gone).
    void clear() noexcept
    {
        brackets_.clear();
        counts_.clear();
    }

  private:
    friend class EventRing;
    std::vector<Bracket> brackets_;
    std::vector<Count> counts_;
};

/// @brief Fixed ring of CUDA-event pairs timing launches into a Profile.
class EventRing
{
  public:
    /// Handle of an open interval (`begin` → `end`).
    using Ticket = std::uint32_t;
    /// `begin` recorded nothing (off, unknown site, full ring, foreign capture).
    static constexpr Ticket kNoTicket = 0xFFFFFFFFu;
    /// Default number of event pairs.
    static constexpr std::size_t kDefaultCapacity = 8192;

    /// @brief An inactive ring of `capacity` pairs (no CUDA call yet).
    /// @param capacity Event pairs, >= 1.
    explicit EventRing(std::size_t capacity = kDefaultCapacity);
    /// @brief Releases the events (pending samples are lost).
    ~EventRing();
    EventRing(const EventRing&) = delete;
    EventRing& operator=(const EventRing&) = delete;

    /// @brief Create the events and the device counter block on the current
    ///        device and bind the profile intervals go to (setup only).
    ///        Idempotent while bound to the same profile.
    /// @param profile Destination (outlives the ring's activity).
    void init(Profile& profile);
    /// @brief Destroy the events and the counter block; pending samples are
    ///        discarded uncounted (call `harvest_all` first to keep them).
    void shutdown() noexcept;
    /// @brief Whether `init` bound a profile.
    /// @return True once initialized.
    [[nodiscard]] bool active() const noexcept { return profile_ != nullptr; }
    /// @brief The bound profile, or null.
    /// @return Profile.
    [[nodiscard]] Profile* profile() const noexcept { return profile_; }
    /// @brief Event pairs of the ring.
    /// @return Capacity.
    [[nodiscard]] std::size_t capacity() const noexcept { return entries_.size(); }
    /// @brief Recorded intervals not yet harvested.
    /// @return Count.
    [[nodiscard]] std::size_t pending() const noexcept { return count_; }

    /// @brief The stream (and its trace lane) scopes record on: the stream of
    ///        the component launch in flight.
    /// @param stream Stream.
    /// @param lane 0 main, 1 deferred.
    void set_stream(cudaStream_t stream, std::uint8_t lane = 0) noexcept
    {
        stream_ = stream;
        lane_ = lane;
    }
    /// @brief Stream of the launch in flight.
    /// @return Stream.
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    /// @brief Trace lane of `stream()`.
    /// @return 0 main, 1 deferred.
    [[nodiscard]] std::uint8_t lane() const noexcept { return lane_; }

    /// @brief Record the trace origin on `stream` (start of a run).
    /// @param stream Stream.
    void mark_origin(cudaStream_t stream);
    /// @brief Open an interval of `site` on `stream` (records one event).
    /// @param stream Stream the bracketed work is enqueued on.
    /// @param site Profile site (`kNoSite` records nothing).
    /// @param lane Trace lane, 0 main, 1 deferred.
    /// @return Ticket for `end`, or `kNoTicket`.
    Ticket begin(cudaStream_t stream, SiteId site, std::uint8_t lane = 0);
    /// @brief Close the interval of `ticket` on `stream`.
    /// @param ticket From `begin` (`kNoTicket` is ignored).
    /// @param stream Same stream as its `begin`.
    void end(Ticket ticket, cudaStream_t stream);
    /// @brief Record every completed interval, oldest first, stopping at the
    ///        first one still in flight. Never waits.
    void harvest_ready();
    /// @brief After the end-of-run synchronization: harvest everything, and
    ///        count what cannot be read (an interval left open by an error)
    ///        as dropped. Never waits.
    void harvest_all();

    /// @brief Route `begin` / `end` into event-record nodes of the graph being
    ///        captured (one `GraphBrackets` per graph instance).
    /// @param into Bracket set of the instance (cleared).
    void begin_capture(GraphBrackets& into);
    /// @brief Resolve the placeholder events of the capture to the graph's
    ///        event-record nodes and leave capture mode.
    /// @param graph The captured graph (kept alive by its owner).
    void end_capture(cudaGraph_t graph);
    /// @brief Leave capture mode after a failed capture.
    void abort_capture() noexcept;
    /// @brief Point the event-record nodes of `exec` at fresh ring events,
    ///        right before `exec` is launched; brackets that find no free
    ///        pair are pointed back at their placeholders and dropped.
    /// @param brackets Bracket set `exec` was instantiated with.
    /// @param exec Executable graph about to be launched.
    void arm(const GraphBrackets& brackets, cudaGraphExec_t exec);

    /// @brief The NVTX message of a site (its key path), registered on first
    ///        use (that call allocates once per site).
    /// @param profile Profile owning the site.
    /// @param site Site id.
    /// @return Registered string (null when no tool is attached).
    nvtx::String name(const Profile& profile, SiteId site);

    /// @brief Device address of one counter of a site, for a kernel to
    ///        `atomicAdd` into; null while inactive.
    /// @param site Site id (the running component: `profile()->active()`).
    /// @param metric Counter.
    /// @return Device pointer or null.
    [[nodiscard]] unsigned long long* counter(SiteId site, Metric metric) const noexcept;
    /// @brief `counter(profile()->active(), metric)`: the counter of the
    ///        component launch in flight (or being captured).
    /// @param metric Counter.
    /// @return Device pointer or null.
    [[nodiscard]] unsigned long long* counter(Metric metric) const noexcept;
    /// @brief Add a host-known amount (the bytes of an async copy of known
    ///        size, a nested loop's iterations) to the counter of the site
    ///        running now. Enqueued work that a step graph captures is
    ///        counted on every replay of that graph (`arm`), not once at
    ///        capture. Nothing outside a site, or while inactive.
    /// @param metric Counter.
    /// @param value Amount [count or bytes].
    void count(Metric metric, std::uint64_t value);
    /// @brief Whether the bound profile records `ATV_PROFILE_SCOPE`
    ///        regions (level `scopes` or `trace`). A component whose work
    ///        is a prebuilt graph enqueues its stages instead when this holds,
    ///        so its scopes bracket them.
    /// @return True at `scopes` and above.
    [[nodiscard]] bool records_scopes() const noexcept
    {
        return (profile_ != nullptr) && profile_->level() >= ProfileLevel::scopes;
    }
    /// @brief Whether `begin` routes into a graph capture.
    /// @return True between `begin_capture` and `end_capture`.
    [[nodiscard]] bool capturing() const noexcept { return capture_ != nullptr; }
    /// @brief Fold the device counters into the profile and zero them:
    ///        one `cudaMemcpyAsync` into pinned memory and one wait on
    ///        `stream`. Retrieve-only (the sanctioned end-of-run sync).
    /// @param stream Stream the copy and the reset are ordered on.
    void collect_counters(cudaStream_t stream);

  private:
    struct Entry
    {
        SiteId site = kNoSite;
        std::uint8_t lane = 0;
        bool closed = false;
        BigInt step = 0;
    };
    static constexpr Ticket kCaptureBit = 0x80000000u;

    void record_(std::size_t slot);
    void pop_() noexcept;
    cudaEvent_t mark_();

    std::vector<cudaEvent_t> start_;
    std::vector<cudaEvent_t> stop_;
    std::vector<Entry> entries_;
    std::size_t head_ = 0;
    std::size_t count_ = 0;
    cudaEvent_t origin_ = nullptr;
    bool origin_recorded_ = false;
    Profile* profile_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::uint8_t lane_ = 0;
    GraphBrackets* capture_ = nullptr;
    std::vector<cudaEvent_t> marks_; ///< placeholders, reused per capture
    std::size_t marks_used_ = 0;
    std::vector<nvtx::String> names_;
    std::vector<std::uint8_t> named_;
    unsigned long long* counters_ = nullptr;      ///< device block
    unsigned long long* counters_host_ = nullptr; ///< pinned mirror
};

/// @brief RAII scope site on the stream of the launch in flight
///        (`ATV_PROFILE_SCOPE` on CUDA). At `scopes` and above it brackets
///        the enclosed enqueues with ring events and pushes the site's NVTX
///        range; below, and on a null ring, it does nothing.
class ProfileScope
{
  public:
    /// @brief Open the scope `site` under the running component site.
    /// @param ring The backend's ring (`ctx.runtime.profile`), may be null.
    /// @param site Interned scope literal.
    ProfileScope(EventRing* ring, const ProfileSite& site);
    /// @brief Close the scope (records the stop event, pops the range).
    ~ProfileScope();
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

  private:
    EventRing* ring_ = nullptr;
    cudaStream_t stream_ = nullptr;
    EventRing::Ticket ticket_ = EventRing::kNoTicket;
    bool pushed_ = false;
};

} // namespace cuda

/// @brief The scope guard `ATV_PROFILE_SCOPE` builds on CUDA.
/// @param ring The backend's ring, may be null.
/// @param site Interned scope literal.
/// @return The RAII guard.
static inline cuda::ProfileScope profile_scope(cuda::EventRing* ring, const ProfileSite& site)
{
    return cuda::ProfileScope(ring, site);
}

} // namespace ATV
