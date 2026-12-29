/// @file core/profile.cpp
/// @brief ATV::Profile: fixed-capacity site table and its JSON export.

#include "atomiverse/core/profile.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ATV
{

namespace
{

constexpr std::array<std::string_view, static_cast<std::size_t>(ProfileCategory::kCount)> kCategoryNames{
    "pair", "bond", "kspace", "neigh", "comm", "output", "modify", "electronic", "other"};
constexpr std::array<std::string_view, 4> kLevelNames{"off", "components", "scopes", "trace"};
constexpr std::array<std::string_view, static_cast<std::size_t>(Metric::kCount)> kMetricNames{
    "launches", "bytes_h2d", "bytes_d2h", "allocations", "allocation_bytes", "iterations", "neighbor_rebuilds"};

/// Process-global scope literals. Interning happens once per call site
/// (function-local static), so the mutex never sits on a hot path.
struct ScopeRegistry
{
    std::mutex mutex;
    std::array<const char*, ProfileSite::kMaxScopes> names{};
    std::size_t count = 0;
};

ScopeRegistry& scopes()
{
    static ScopeRegistry registry;
    return registry;
}

std::size_t scope_slot(SiteId parent, std::uint16_t scope, std::size_t mask)
{
    return (static_cast<std::size_t>(parent) * 257u + scope) & mask;
}

void append_escaped(std::string& out, std::string_view s)
{
    out.push_back('"');
    for (const char c : s)
    {
        switch (c)
        {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20)
            {
                static constexpr char hex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xf]);
                out.push_back(hex[c & 0xf]);
            }
            else
            {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
}

void append_number(std::string& out, double v)
{
    if (!std::isfinite(v))
    {
        out += "null";
        return;
    }
    char buf[32];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}

void append_integer(std::string& out, long long v)
{
    char buf[24];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}

void append_unsigned(std::string& out, unsigned long long v)
{
    char buf[24];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    out.append(buf, res.ptr);
}

void append_field(std::string& out, std::string_view name)
{
    append_escaped(out, name);
    out.push_back(':');
}

} // namespace

std::string_view category_name(ProfileCategory category) noexcept
{
    const auto i = static_cast<std::size_t>(category);
    return i < kCategoryNames.size() ? kCategoryNames[i] : "other";
}

std::string_view level_name(ProfileLevel level) noexcept
{
    const auto i = static_cast<std::size_t>(level);
    return i < kLevelNames.size() ? kLevelNames[i] : "off";
}

ProfileLevel parse_profile_level(std::string_view name)
{
    for (std::size_t i = 0; i < kLevelNames.size(); ++i)
    {
        if (kLevelNames[i] == name)
            return static_cast<ProfileLevel>(i);
    }
    throw std::invalid_argument("unknown profile level '" + std::string(name) +
                                "'; use one of: off, components, scopes, trace");
}

std::string ProfileKey::path() const
{
    // A scope opened outside any component launch has no parent identity.
    if (node.empty() && phase.empty() && component.empty())
        return scope;
    std::string p = node + "/" + phase + "/" + component;
    if (!scope.empty())
        p += "/" + scope;
    return p;
}

ProfileSite::ProfileSite(const char* literal)
{
    auto& reg = scopes();
    std::scoped_lock lock(reg.mutex);
    for (std::size_t i = 0; i < reg.count; ++i)
    {
        if (std::strcmp(reg.names[i], literal) == 0)
        {
            id_ = static_cast<std::uint16_t>(i);
            return;
        }
    }
    if (reg.count == kMaxScopes)
    {
        throw std::length_error("ProfileSite: more than " + std::to_string(kMaxScopes) +
                                " distinct profile scope literals");
    }
    reg.names[reg.count] = literal;
    id_ = static_cast<std::uint16_t>(reg.count++);
}

std::string_view ProfileSite::name(std::uint16_t id) noexcept
{
    auto& reg = scopes();
    std::scoped_lock lock(reg.mutex);
    return id < reg.count ? std::string_view(reg.names[id]) : std::string_view();
}

Profile::Profile(std::string_view backend, std::string_view clock) : backend_(backend), clock_(clock)
{
    sites_.reserve(kMaxSites);
    scope_index_.fill(kNoSite);
}

void Profile::set_level(ProfileLevel level)
{
    if (level == ProfileLevel::trace && trace_.capacity() < kTraceCapacity)
        trace_.reserve(kTraceCapacity);
    level_ = level;
}

SiteId Profile::register_site(ProfileKey key, const void* instance)
{
    if (!key.scope.empty())
    {
        throw std::invalid_argument("Profile::register_site: '" + key.path() +
                                    "' carries a scope; scopes are recorded with ATV_PROFILE_SCOPE");
    }
    // Sites of other instances under the same key carry "#<ordinal>"; the
    // first instance keeps the bare name.
    std::uint16_t instances = 0;
    SiteId freed = kNoSite;
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        Site& s = sites_[i];
        if (is_scope(static_cast<SiteId>(i)) || s.key.node != key.node || s.key.phase != key.phase ||
            s.key.category != key.category)
            continue;
        const std::string_view name = s.key.component;
        const std::string_view base = s.ordinal > 1 ? name.substr(0, name.rfind('#')) : name;
        if (base != key.component)
            continue;
        if (s.instance == instance)
        {
            s.released = false;
            return static_cast<SiteId>(i);
        }
        if (s.released && freed == kNoSite)
            freed = static_cast<SiteId>(i);
        ++instances;
    }
    if (freed != kNoSite)
    {
        sites_[freed].instance = instance;
        sites_[freed].released = false;
        return freed;
    }
    if (sites_.size() >= kMaxSites)
        throw std::length_error("Profile: more than " + std::to_string(kMaxSites) + " sites (" + key.path() + ")");
    Site site;
    site.instance = instance;
    site.ordinal = static_cast<std::uint16_t>(instances + 1);
    if (site.ordinal > 1)
        key.component += "#" + std::to_string(site.ordinal);
    site.key = std::move(key);
    sites_.push_back(std::move(site));
    return static_cast<SiteId>(sites_.size() - 1);
}

void Profile::release(const void* instance) noexcept
{
    for (Site& site : sites_)
    {
        if (instance != nullptr && site.instance == instance)
            site.released = true;
    }
}

void Profile::record(SiteId site, double seconds) noexcept
{
    if (site >= sites_.size())
    {
        ++dropped_;
        return;
    }
    auto& st = sites_[site].stat;
    st.total_s += seconds;
    st.sumsq_s2 += seconds * seconds;
    st.min_s = std::min(st.min_s, seconds);
    st.max_s = std::max(st.max_s, seconds);
    ++st.calls;
}

SiteId Profile::scope_site(SiteId parent, std::uint16_t scope) noexcept
{
    constexpr std::size_t mask = kScopeIndex - 1;
    std::size_t slot = scope_slot(parent, scope, mask);
    for (std::size_t probe = 0; probe < kScopeIndex; ++probe)
    {
        const SiteId id = scope_index_[slot];
        if (id == kNoSite)
        {
            if (sites_.size() >= kMaxSites)
                break;
            // Empty key strings: SSO, no allocation; capacity is reserved.
            Site site;
            site.parent = parent;
            site.scope = scope;
            sites_.push_back(site);
            const auto created = static_cast<SiteId>(sites_.size() - 1);
            scope_index_[slot] = created;
            return created;
        }
        if (sites_[id].parent == parent && sites_[id].scope == scope)
            return id;
        slot = (slot + 1) & mask;
    }
    ++dropped_;
    return kNoSite;
}

void Profile::add(SiteId site, Metric metric, std::uint64_t value) noexcept
{
    if (site >= sites_.size() || metric >= Metric::kCount)
        return;
    sites_[site].metrics[static_cast<std::size_t>(metric)] += value;
}

void Profile::trace(SiteId site, BigInt step, std::int64_t t0_ns, std::int64_t t1_ns, std::uint8_t stream) noexcept
{
    if (level_ < ProfileLevel::trace)
        return;
    if (trace_.size() >= trace_.capacity())
    {
        ++dropped_;
        return;
    }
    trace_.push_back(TraceEvent{site, stream, step, t0_ns, t1_ns});
}

void Profile::set_loop(double seconds, BigInt steps, LocalInt nlocal, LocalInt nghost) noexcept
{
    loop_seconds_ += seconds;
    steps_ += steps;
    nlocal_ = nlocal;
    nghost_ = nghost;
}

void Profile::reset() noexcept
{
    for (auto& s : sites_)
    {
        s.stat = ProfileStat{};
        s.metrics.fill(0);
    }
    trace_.clear();
    loop_seconds_ = 0.0;
    steps_ = 0;
    nlocal_ = -1;
    nghost_ = -1;
    dropped_ = 0;
    ranks_ = Ranks{};
    reduced_ = false;
}

ProfileKey Profile::key(SiteId site) const
{
    const Site& s = sites_.at(site);
    if (s.parent == kNoSite && s.scope == std::numeric_limits<std::uint16_t>::max())
        return s.key;
    ProfileKey k;
    if (s.parent != kNoSite)
        k = sites_.at(s.parent).key;
    k.scope = std::string(ProfileSite::name(s.scope));
    return k;
}

ProfileCategory Profile::category(SiteId site) const noexcept
{
    if (site >= sites_.size())
        return ProfileCategory::other;
    const Site& s = sites_[site];
    if (s.parent != kNoSite && s.parent < sites_.size())
        return sites_[s.parent].key.category;
    return s.key.category;
}

bool Profile::is_scope(SiteId site) const noexcept
{
    return site < sites_.size() && sites_[site].scope != std::numeric_limits<std::uint16_t>::max();
}

const ProfileStat& Profile::stat(SiteId site) const noexcept { return sites_[site].stat; }

ProfileStat Profile::stat_of(const void* instance) const noexcept
{
    ProfileStat sum;
    for (const Site& site : sites_)
    {
        if (instance == nullptr || site.instance != instance)
            continue;
        sum.total_s += site.stat.total_s;
        sum.sumsq_s2 += site.stat.sumsq_s2;
        sum.min_s = std::min(sum.min_s, site.stat.min_s);
        sum.max_s = std::max(sum.max_s, site.stat.max_s);
        sum.calls += site.stat.calls;
    }
    return sum;
}

const std::array<std::uint64_t, static_cast<std::size_t>(Metric::kCount)>& Profile::metrics(SiteId site) const noexcept
{
    return sites_[site].metrics;
}

std::span<const TraceEvent> Profile::trace_events() const noexcept { return {trace_.data(), trace_.size()}; }

std::array<ProfileStat, static_cast<std::size_t>(ProfileCategory::kCount)> Profile::by_category() const noexcept
{
    std::array<ProfileStat, static_cast<std::size_t>(ProfileCategory::kCount)> out{};
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        if (is_scope(static_cast<SiteId>(i)))
            continue;
        const auto& src = sites_[i].stat;
        auto& dst = out[static_cast<std::size_t>(sites_[i].key.category)];
        dst.total_s += src.total_s;
        dst.sumsq_s2 += src.sumsq_s2;
        dst.calls += src.calls;
        dst.min_s = std::min(dst.min_s, src.min_s);
        dst.max_s = std::max(dst.max_s, src.max_s);
    }
    return out;
}

std::uint64_t Profile::site_table_hash() const
{
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::string_view bytes) {
        for (const char c : bytes)
        {
            h ^= static_cast<unsigned char>(c);
            h *= 1099511628211ull;
        }
    };
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        if (is_scope(static_cast<SiteId>(i)))
            continue;
        mix(sites_[i].key.path());
        mix(category_name(sites_[i].key.category));
        mix(std::string_view("\n", 1));
    }
    return h;
}

void Profile::set_ranks(Ranks ranks)
{
    if (ranks.sites.size() != sites_.size())
        throw std::invalid_argument("Profile::set_ranks: one RankSpread per site is required");
    ranks_ = std::move(ranks);
    reduced_ = true;
}

std::string Profile::json() const
{
    std::string out;
    out.reserve(256 + 320 * sites_.size() + 80 * trace_.size());
    out += '{';
    append_field(out, "schema");
    append_escaped(out, "atomiverse.profile/1");
    out += ',';
    append_field(out, "backend");
    append_escaped(out, backend_);
    out += ',';
    append_field(out, "level");
    append_escaped(out, level_name(level_));
    out += ',';
    append_field(out, "clock");
    append_escaped(out, clock_);
    out += ',';
    append_field(out, "ranks");
    append_integer(out, ranks() ? ranks_.ranks : 1);
    out += ',';
    append_field(out, "steps");
    append_integer(out, steps_);
    out += ',';
    append_field(out, "loop_seconds");
    append_number(out, loop_seconds_);
    out += ',';
    append_field(out, "dropped_samples");
    append_unsigned(out, dropped_);
    out += ',';
    append_field(out, "incomplete");
    out += dropped_ > 0 ? "true" : "false";
    out += ',';
    append_field(out, "sites");
    out += '[';
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        const auto id = static_cast<SiteId>(i);
        const ProfileKey k = key(id);
        const ProfileStat& st = sites_[i].stat;
        if (i)
            out += ',';
        out += '{';
        append_field(out, "key");
        append_escaped(out, k.path());
        out += ',';
        append_field(out, "node");
        append_escaped(out, k.node);
        out += ',';
        append_field(out, "phase");
        append_escaped(out, k.phase);
        out += ',';
        append_field(out, "component");
        append_escaped(out, k.component);
        out += ',';
        append_field(out, "scope");
        append_escaped(out, k.scope);
        out += ',';
        append_field(out, "category");
        append_escaped(out, category_name(k.category));
        out += ',';
        append_field(out, "calls");
        append_unsigned(out, st.calls);
        out += ',';
        append_field(out, "total_s");
        append_number(out, st.total_s);
        out += ',';
        append_field(out, "min_s");
        append_number(out, st.calls ? st.min_s : std::nan(""));
        out += ',';
        append_field(out, "max_s");
        append_number(out, st.calls ? st.max_s : std::nan(""));
        out += ',';
        append_field(out, "sumsq_s2");
        append_number(out, st.sumsq_s2);
        const RankSpread spread = ranks() ? ranks_.sites[i] : RankSpread{};
        out += ',';
        append_field(out, "rank_min_s");
        append_number(out, spread.min);
        out += ',';
        append_field(out, "rank_avg_s");
        append_number(out, spread.avg);
        out += ',';
        append_field(out, "rank_max_s");
        append_number(out, spread.max);
        out += ',';
        append_field(out, "metrics");
        out += '{';
        bool first = true;
        for (std::size_t m = 0; m < sites_[i].metrics.size(); ++m)
        {
            if (sites_[i].metrics[m] == 0)
                continue;
            if (!first)
                out += ',';
            first = false;
            append_field(out, kMetricNames[m]);
            append_unsigned(out, sites_[i].metrics[m]);
        }
        out += "}}";
    }
    out += "],";
    append_field(out, "gauges");
    out += '{';
    append_field(out, "nlocal");
    if (nlocal_ < 0)
    {
        out += "null";
    }
    else
    {
        append_integer(out, nlocal_);
    }
    out += ',';
    append_field(out, "nghost");
    if (nghost_ < 0)
    {
        out += "null";
    }
    else
    {
        append_integer(out, nghost_);
    }
    out += "},";
    append_field(out, "trace");
    out += '[';
    for (std::size_t i = 0; i < trace_.size(); ++i)
    {
        const TraceEvent& e = trace_[i];
        if (i)
            out += ',';
        out += '{';
        append_field(out, "site");
        append_integer(out, e.site);
        out += ',';
        append_field(out, "step");
        append_integer(out, e.step);
        out += ',';
        append_field(out, "t0_ns");
        append_integer(out, e.t0_ns);
        out += ',';
        append_field(out, "t1_ns");
        append_integer(out, e.t1_ns);
        out += ',';
        append_field(out, "stream");
        append_escaped(out, e.stream == 0 ? "main" : "defer");
        out += '}';
    }
    out += "]}";
    return out;
}

} // namespace ATV
