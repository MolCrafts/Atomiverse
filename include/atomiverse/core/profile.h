/// @file core/profile.h
/// @brief The one profiling data model both backends fill: `ATV::Profile`.
///
/// A `Profile` is a fixed-capacity table of *sites*. A site is one timed unit
/// identified by the key path `<node>/<phase>/<component>[/<scope>]`, e.g.
/// `md/force/pair_lj_cut` or `md/force/kspace_pppm/pppm/fft`. Component
/// sites are registered at build time (`register_site`); scope sites are
/// interned lazily from a process-global literal (`ProfileSite`) under the
/// component that is running when the scope opens. Recording never allocates:
/// the site table, the scope index and the trace ring are reserved up front.
///
/// The Profile is CUDA-free and timing-source-agnostic: the CPU records
/// `steady_clock` intervals, the CUDA backend event-elapsed intervals. It only
/// stores and serializes (`json()`, schema `atomiverse.profile/1`); analysis
/// (Chrome trace, comparisons) belongs to Python. Rank aggregation lives in
/// `cpu/record/profile_report.h`. @see docs/developer/profiling.md
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/precision.h"

namespace ATV
{

/// @brief Reporting section of a site, declared by the component
///        (`Component::profile_category()`): the eight MD timing sections plus
///        `electronic`.
enum class ProfileCategory : std::uint8_t
{
    pair,
    bond,
    kspace,
    neigh,
    comm,
    output,
    modify,
    electronic,
    other,
    kCount
};

/// @brief How much a run records. Each level includes the previous one.
enum class ProfileLevel : std::uint8_t
{
    off,        ///< nothing is recorded
    components, ///< one interval per component launch (and Runtime comm)
    scopes,     ///< plus `ATV_PROFILE_SCOPE` regions inside components
    trace       ///< plus a per-interval event ring (absolute offsets)
};

/// @brief Counters a site may carry beside its time.
enum class Metric : std::uint8_t
{
    launches,
    bytes_h2d,
    bytes_d2h,
    allocations,
    allocation_bytes,
    iterations,
    neighbor_rebuilds,
    kCount
};

/// @brief Dense index of a site in one Profile.
using SiteId = std::uint16_t;
/// @brief "No site": an unknown or unregistrable site.
inline constexpr SiteId kNoSite = std::numeric_limits<SiteId>::max();

/// @brief Lower-case name of a category ("pair", ..., "other").
/// @param category Category.
/// @return Static name.
std::string_view category_name(ProfileCategory category) noexcept;
/// @brief Name of a level ("off", "components", "scopes", "trace").
/// @param level Level.
/// @return Static name.
std::string_view level_name(ProfileLevel level) noexcept;
/// @brief The level named `name` (the inverse of `level_name`).
/// @param name "off", "components", "scopes" or "trace".
/// @return The level.
/// @throws std::invalid_argument for any other name.
ProfileLevel parse_profile_level(std::string_view name);

/// @brief Identity of a site. `scope` is empty for a whole launch.
struct ProfileKey
{
    std::string node;                                  ///< loop node, e.g. "md"
    std::string phase;                                 ///< phase name, e.g. "force" ("runtime" for comm)
    ProfileCategory category = ProfileCategory::other; ///< reporting section
    std::string component;                             ///< component `name()`
    std::string scope;                                 ///< scope literal, "" for a whole launch

    /// @brief The key path `<node>/<phase>/<component>[/<scope>]`.
    /// @return The path (the NVTX message of the site as well).
    [[nodiscard]] std::string path() const;
    bool operator==(const ProfileKey&) const = default;
};

/// @brief Accumulated intervals of one site [s].
struct ProfileStat
{
    double total_s = 0.0;                                   ///< sum of intervals [s]
    double min_s = std::numeric_limits<double>::infinity(); ///< shortest [s]
    double max_s = 0.0;                                     ///< longest [s]
    double sumsq_s2 = 0.0;                                  ///< sum of squared intervals [s²]
    std::uint64_t calls = 0;                                ///< recorded intervals
};

/// @brief Cross-rank min / mean / max of one per-rank quantity.
struct RankSpread
{
    double min = std::numeric_limits<double>::quiet_NaN(); ///< smallest rank
    double avg = std::numeric_limits<double>::quiet_NaN(); ///< rank mean
    double max = std::numeric_limits<double>::quiet_NaN(); ///< largest rank
};

/// @brief One recorded interval at `ProfileLevel::trace`.
struct TraceEvent
{
    SiteId site = kNoSite;   ///< site of the interval
    std::uint8_t stream = 0; ///< 0 main, 1 deferred stream
    BigInt step = 0;         ///< loop step of the interval
    std::int64_t t0_ns = 0;  ///< start since the trace origin [ns]
    std::int64_t t1_ns = 0;  ///< end since the trace origin [ns]
};

/// @brief A scope literal interned once into a process-global id.
///
/// Declared `static const` at the scope (`ATV_PROFILE_SCOPE` does it), so
/// the interning cost is paid once per call site. Equal literals share an id.
class ProfileSite
{
  public:
    /// Upper bound on distinct scope literals in one process.
    static constexpr std::size_t kMaxScopes = 256;
    /// @brief Intern `literal` (must have static storage duration).
    /// @param literal Scope name, e.g. "pppm/fft".
    /// @throws std::length_error past `kMaxScopes` distinct literals.
    explicit ProfileSite(const char* literal);
    /// @brief The process-global scope id.
    /// @return Dense id < `kMaxScopes`.
    [[nodiscard]] std::uint16_t id() const noexcept { return id_; }
    /// @brief The literal of an interned scope id.
    /// @param id Id from `id()`.
    /// @return The literal ("" for an unknown id).
    static std::string_view name(std::uint16_t id) noexcept;

  private:
    std::uint16_t id_;
};

/// @brief Fixed-capacity per-site timing table of one run.
///
/// Built once (`set_level`, `register_site` at component build), then
/// recorded into from the step loop without allocation. Copyable: a copy is
/// how a rank-reduced profile is produced at the end of a run.
class Profile
{
  public:
    /// Site capacity, reserved at construction.
    static constexpr std::size_t kMaxSites = 1024;
    /// Trace events kept at `ProfileLevel::trace` (later ones are dropped).
    static constexpr std::size_t kTraceCapacity = std::size_t{1} << 16;

    /// @brief Cross-rank statistics of a reduced profile.
    struct Ranks
    {
        int ranks = 1;                 ///< ranks of the reducing communicator
        std::vector<RankSpread> sites; ///< per site total [s]; scope sites NaN
        std::array<RankSpread, static_cast<std::size_t>(ProfileCategory::kCount)>
            categories{};    ///< per-category total [s]
        RankSpread loop{};   ///< loop wall [s]
        RankSpread nlocal{}; ///< owned rows at the last step
        RankSpread nghost{}; ///< ghost rows at the last step
    };

    /// @brief An empty profile.
    /// @param backend "cpu" or "cuda" (serialized as `backend`).
    /// @param clock Interval source (serialized as `clock`), e.g.
    ///        "steady_clock", "cuda_event".
    Profile(std::string_view backend, std::string_view clock);

    /// @brief Select what is recorded. Build-time: allocates the trace ring
    ///        the first time `trace` is selected.
    /// @param level New level.
    void set_level(ProfileLevel level);
    /// @brief The level in force (`off` while a `Suspension` is alive).
    /// @return Current level.
    [[nodiscard]] ProfileLevel level() const noexcept { return level_; }

    /// @brief Register a site (build time). Idempotent: an equal key from the
    ///        same instance returns the existing id and keeps its samples.
    ///        A second instance under an equal key (two objects of one style
    ///        in one phase) gets its own site, its component suffixed with
    ///        an ordinal: `lj/cut`, `lj/cut#2`, ... It takes over a site that
    ///        `release` freed before it gets a new one.
    /// @param key Site identity; `key.scope` must be empty.
    /// @param instance The object the site times (a component), or null for
    ///        a site that has no instance (Runtime comm).
    /// @return The site id.
    /// @throws std::length_error when `kMaxSites` sites exist.
    /// @throws std::invalid_argument for a key with a scope.
    SiteId register_site(ProfileKey key, const void* instance = nullptr);
    /// @brief Free the sites of a destroyed component for its successor.
    ///
    /// A nested solver builds new components for every solve. Their sites
    /// continue the ones of the components they replace, so the table does not
    /// grow with the number of solves. Until then the samples stay readable.
    /// @param instance The object given to `register_site`.
    void release(const void* instance) noexcept;

    /// @brief Add one interval to a site (hot path: no allocation).
    ///        An unknown id is dropped and counted in `dropped_samples`.
    /// @param site Site id.
    /// @param seconds Interval [s].
    void record(SiteId site, double seconds) noexcept;
    /// @brief The scope site of `scope` under the component site `parent`,
    ///        created on first use without allocation.
    /// @param parent Running component site (`active()`), or `kNoSite`.
    /// @param scope Interned scope id (`ProfileSite::id`).
    /// @return The site, or `kNoSite` (counted as dropped) when full.
    SiteId scope_site(SiteId parent, std::uint16_t scope) noexcept;
    /// @brief Count samples lost before they reached a site (a full event
    ///        ring, an interval left open by an error).
    /// @param n Samples.
    void drop(std::uint64_t n = 1) noexcept { dropped_ += n; }
    /// @brief Add to a counter of a site. An unknown id is ignored.
    /// @param site Site id.
    /// @param metric Counter.
    /// @param value Amount [count or bytes].
    void add(SiteId site, Metric metric, std::uint64_t value) noexcept;
    /// @brief Append a trace event (only at `ProfileLevel::trace`). A full
    ///        ring drops the event and counts it.
    /// @param site Site id.
    /// @param step Loop step.
    /// @param t0_ns Start since the trace origin [ns].
    /// @param t1_ns End since the trace origin [ns].
    /// @param stream 0 main, 1 deferred.
    void trace(SiteId site, BigInt step, std::int64_t t0_ns, std::int64_t t1_ns, std::uint8_t stream = 0) noexcept;
    /// @brief Account loop wall time and the latest row counts.
    /// @param seconds Wall time added to the loop total [s].
    /// @param steps Steps completed in that time.
    /// @param nlocal Owned rows at the last step.
    /// @param nghost Ghost rows at the last step.
    void set_loop(double seconds, BigInt steps, LocalInt nlocal, LocalInt nghost) noexcept;
    /// @brief Clear samples, counters, gauges, trace and rank statistics;
    ///        keep every site and the level.
    void reset() noexcept;

    /// @brief The component site running now (scope parent).
    /// @return Site id or `kNoSite`.
    [[nodiscard]] SiteId active() const noexcept { return active_; }
    /// @brief Mark the component site running now (Runtime only).
    /// @param site Site id or `kNoSite`.
    void set_active(SiteId site) noexcept { active_ = site; }
    /// @brief The loop step trace events are stamped with.
    /// @return Step.
    [[nodiscard]] BigInt step() const noexcept { return step_; }
    /// @brief Set the loop step (Runtime only, once per step).
    /// @param step Step.
    void set_step(BigInt step) noexcept { step_ = step; }
    /// @brief Origin of trace offsets on the recording clock [ns].
    /// @return Origin.
    [[nodiscard]] std::int64_t trace_origin_ns() const noexcept { return trace_origin_ns_; }
    /// @brief Set the origin of trace offsets on the recording clock [ns].
    /// @param ns Origin.
    void set_trace_origin_ns(std::int64_t ns) noexcept { trace_origin_ns_ = ns; }

    /// @brief RAII: records nothing while alive (setup outside the loop).
    class Suspension
    {
      public:
        explicit Suspension(Profile& profile) noexcept : profile_(profile), saved_(profile.level_)
        {
            profile_.level_ = ProfileLevel::off;
        }
        ~Suspension() { profile_.level_ = saved_; }
        Suspension(const Suspension&) = delete;
        Suspension& operator=(const Suspension&) = delete;

      private:
        Profile& profile_;
        ProfileLevel saved_;
    };

    /// @brief Number of sites (component and scope).
    /// @return Site count.
    [[nodiscard]] std::size_t size() const noexcept { return sites_.size(); }
    /// @brief Key of a site; a scope site inherits node, phase, category and
    ///        component from its parent.
    /// @param site Site id < `size()`.
    /// @return The key.
    [[nodiscard]] ProfileKey key(SiteId site) const;
    /// @brief Category of a site without building its key (no allocation);
    ///        a scope site reports its parent's.
    /// @param site Site id.
    /// @return The category (`other` for an unknown id).
    [[nodiscard]] ProfileCategory category(SiteId site) const noexcept;
    /// @brief True for a scope site.
    /// @param site Site id < `size()`.
    /// @return Whether it is a scope site.
    [[nodiscard]] bool is_scope(SiteId site) const noexcept;
    /// @brief Accumulated intervals of a site.
    /// @param site Site id < `size()`.
    /// @return The statistics.
    [[nodiscard]] const ProfileStat& stat(SiteId site) const noexcept;
    /// @brief Accumulated intervals of one component over all its sites (one
    ///        per phase that launches it); scopes are inside those intervals.
    /// @param instance The component a driver mounts.
    /// @return The statistics; `calls == 0` when it was never timed.
    [[nodiscard]] ProfileStat stat_of(const void* instance) const noexcept;
    /// @brief Counters of a site.
    /// @param site Site id < `size()`.
    /// @return One value per `Metric`.
    [[nodiscard]] const std::array<std::uint64_t, static_cast<std::size_t>(Metric::kCount)>& metrics(
        SiteId site) const noexcept;
    /// @brief Recorded trace events, in recording order.
    /// @return The events.
    [[nodiscard]] std::span<const TraceEvent> trace_events() const noexcept;
    /// @brief Per-category sums over component sites (scopes excluded, they
    ///        are inside their component's interval).
    /// @return One statistic per category.
    [[nodiscard]] std::array<ProfileStat, static_cast<std::size_t>(ProfileCategory::kCount)> by_category()
        const noexcept;

    /// @brief Loop wall time [s].
    /// @return Seconds.
    [[nodiscard]] double loop_seconds() const noexcept { return loop_seconds_; }
    /// @brief Steps accounted by `set_loop`.
    /// @return Steps.
    [[nodiscard]] BigInt steps() const noexcept { return steps_; }
    /// @brief Owned rows at the last step, or -1.
    /// @return Rows.
    [[nodiscard]] LocalInt nlocal() const noexcept { return nlocal_; }
    /// @brief Ghost rows at the last step, or -1.
    /// @return Rows.
    [[nodiscard]] LocalInt nghost() const noexcept { return nghost_; }
    /// @brief Samples lost to a full table or ring or an unknown site.
    /// @return Count; > 0 marks the profile incomplete.
    [[nodiscard]] std::uint64_t dropped_samples() const noexcept { return dropped_; }
    /// @brief Serialized backend name.
    /// @return "cpu" or "cuda".
    [[nodiscard]] const std::string& backend() const noexcept { return backend_; }

    /// @brief FNV-1a hash of the component site table (paths and categories
    ///        in order). Ranks that can be reduced together agree on it.
    /// @return Hash.
    [[nodiscard]] std::uint64_t site_table_hash() const;
    /// @brief Attach cross-rank statistics (`reduce_profile` only).
    /// @param ranks Statistics; `ranks.sites` has one entry per site.
    void set_ranks(Ranks ranks);
    /// @brief Cross-rank statistics, or null for a rank-local profile.
    /// @return Statistics or null.
    [[nodiscard]] const Ranks* ranks() const noexcept { return reduced_ ? &ranks_ : nullptr; }

    /// @brief Serialize as `atomiverse.profile/1` JSON (the only export).
    /// @return One JSON object.
    [[nodiscard]] std::string json() const;

  private:
    struct Site
    {
        ProfileKey key;                 ///< empty strings for a scope site (no allocation)
        const void* instance = nullptr; ///< object timed by a component site
        std::uint16_t ordinal = 1;      ///< instance ordinal under an equal key
        bool released = false;          ///< the instance is destroyed
        SiteId parent = kNoSite;
        std::uint16_t scope = std::numeric_limits<std::uint16_t>::max();
        ProfileStat stat;
        std::array<std::uint64_t, static_cast<std::size_t>(Metric::kCount)> metrics{};
    };
    static constexpr std::size_t kScopeIndex = 2048;

    std::string backend_;
    std::string clock_;
    ProfileLevel level_ = ProfileLevel::off;
    std::vector<Site> sites_;
    std::array<SiteId, kScopeIndex> scope_index_{};
    std::vector<TraceEvent> trace_;
    SiteId active_ = kNoSite;
    BigInt step_ = 0;
    std::int64_t trace_origin_ns_ = 0;
    double loop_seconds_ = 0.0;
    BigInt steps_ = 0;
    LocalInt nlocal_ = -1;
    LocalInt nghost_ = -1;
    std::uint64_t dropped_ = 0;
    Ranks ranks_{};
    bool reduced_ = false;
};

} // namespace ATV

/// @brief Time the enclosing block as a scope site of the running component.
///
/// `profile` is the backend's profile handle (`ATV::Profile*` on CPU); the
/// backend header that defines `ATV::profile_scope` for that handle must be
/// included (`cpu/device/profile_scope.h`). The literal is interned once.
#define ATV_PROFILE_SCOPE_ON(profile, literal)                                                                         \
    static const ::ATV::ProfileSite ATV_PROFILE_NAME_(_atv_site_, __LINE__){literal};                                  \
    const auto ATV_PROFILE_NAME_(_atv_scope_, __LINE__) =                                                              \
        ::ATV::profile_scope((profile), ATV_PROFILE_NAME_(_atv_site_, __LINE__))
/// @brief `ATV_PROFILE_SCOPE_ON` on the profile of a launch context.
#define ATV_PROFILE_SCOPE(ctx, literal) ATV_PROFILE_SCOPE_ON((ctx).runtime.profile, literal)
#define ATV_PROFILE_CAT_(a, b) a##b
#define ATV_PROFILE_NAME_(a, b) ATV_PROFILE_CAT_(a, b)
