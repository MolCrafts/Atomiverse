/// @file cpu/record/profile_report.cpp
/// @brief Cross-rank reduction of an ATV::Profile and the end-of-run tables.

#include "atomiverse/cpu/record/profile_report.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/report.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV {
namespace cpu {

namespace {

constexpr std::size_t kCategories =
    static_cast<std::size_t>(ProfileCategory::kCount);

/// LAMMPS section label of a category ("Pair", "Bond", ..., "Electronic").
std::string section_label(ProfileCategory category) {
    if (category == ProfileCategory::kspace)
        return "Kspace";
    std::string name(category_name(category));
    name[0] = static_cast<char>(name[0] - 'a' + 'A');
    return name;
}

#ifdef ATV_HAS_MPI
/// The driver's domain communicator: the spatial decomposition's, or null
/// for a single rank or a full replica (the same rule as the reneighbour and
/// criterion collectives).
MPI_Comm domain_comm(const Context& ctx) {
    const auto* dd = ctx.md.dd;
    if (ctx.mpi_size > 1 && dd != nullptr && dd->cart_comm != MPI_COMM_NULL)
        return dd->cart_comm;
    return MPI_COMM_NULL;
}
#endif

RankSpread spread(double mn, double sum, double mx, int ranks) {
    return RankSpread{mn, sum / ranks, mx};
}

} // namespace

Profile reduce_profile(const Profile& local, const Context& ctx) {
    std::vector<SiteId> components;
    for (std::size_t i = 0; i < local.size(); ++i)
        if (!local.is_scope(static_cast<SiteId>(i)))
            components.push_back(static_cast<SiteId>(i));
    const auto categories = local.by_category();

    // [component totals | category totals | loop | nlocal | nghost]
    const std::size_t n = components.size() + kCategories + 3;
    std::vector<double> values(n);
    for (std::size_t k = 0; k < components.size(); ++k)
        values[k] = local.stat(components[k]).total_s;
    for (std::size_t c = 0; c < kCategories; ++c)
        values[components.size() + c] = categories[c].total_s;
    values[n - 3] = local.loop_seconds();
    values[n - 2] = std::max<double>(local.nlocal(), 0.0);
    values[n - 1] = std::max<double>(local.nghost(), 0.0);
    std::vector<double> vmin = values, vmax = values, vsum = values;
    int ranks = 1;
#ifdef ATV_HAS_MPI
    if (const MPI_Comm comm = domain_comm(ctx); comm != MPI_COMM_NULL) {
        MPI_Comm_size(comm, &ranks);
        // Every rank completes the agreement before any rank throws, so a
        // mismatch fails collectively instead of deadlocking the next call.
        std::uint64_t hash = local.site_table_hash();
        std::uint64_t lo = 0, hi = 0;
        MPI_Allreduce(&hash, &lo, 1, MPI_UINT64_T, MPI_MIN, comm);
        MPI_Allreduce(&hash, &hi, 1, MPI_UINT64_T, MPI_MAX, comm);
        if (lo != hi)
            throw std::runtime_error(
                "reduce_profile: the ranks of this driver registered different "
                "profile sites. Every rank must build the same plan, and a "
                "component's name() must not depend on rank-local data (give "
                "it a rank-independent name).");
        const int count = static_cast<int>(n);
        MPI_Allreduce(values.data(), vmin.data(), count, MPI_DOUBLE, MPI_MIN,
                      comm);
        MPI_Allreduce(values.data(), vmax.data(), count, MPI_DOUBLE, MPI_MAX,
                      comm);
        MPI_Allreduce(values.data(), vsum.data(), count, MPI_DOUBLE, MPI_SUM,
                      comm);
    }
#else
    (void)ctx;
#endif
    Profile::Ranks r;
    r.ranks = ranks;
    r.sites.assign(local.size(), RankSpread{});
    for (std::size_t k = 0; k < components.size(); ++k)
        r.sites[components[k]] = spread(vmin[k], vsum[k], vmax[k], ranks);
    for (std::size_t c = 0; c < kCategories; ++c) {
        const std::size_t i = components.size() + c;
        r.categories[c] = spread(vmin[i], vsum[i], vmax[i], ranks);
    }
    r.loop = spread(vmin[n - 3], vsum[n - 3], vmax[n - 3], ranks);
    r.nlocal = spread(vmin[n - 2], vsum[n - 2], vmax[n - 2], ranks);
    r.nghost = spread(vmin[n - 1], vsum[n - 1], vmax[n - 1], ranks);
    Profile out = local;
    out.set_ranks(std::move(r));
    return out;
}

void emit_profile_table(const Profile& reduced, std::string_view stage) {
    const Profile::Ranks* ranks = reduced.ranks();
    if (ranks == nullptr)
        throw std::invalid_argument(
            "emit_profile_table: pass the output of reduce_profile");
    std::string title = "Timing breakdown [" + std::string(stage)
                        + "]  ranks=" + std::to_string(ranks->ranks)
                        + "  steps=" + std::to_string(reduced.steps());
    if (reduced.dropped_samples() > 0)
        title += "  INCOMPLETE (" + std::to_string(reduced.dropped_samples())
                 + " samples dropped)";
    report::Table t(title, {{"Section", 10, report::Align::Left},
                            {"min(s)"},
                            {"avg(s)"},
                            {"max(s)"},
                            {"%varavg"},
                            {"%total"}});
    const double loop_avg = ranks->loop.avg;
    for (std::size_t c = 0; c < kCategories; ++c) {
        const RankSpread& s = ranks->categories[c];
        const double var = s.avg > 0.0 ? 100.0 * (s.max - s.avg) / s.avg : 0.0;
        const double pct = loop_avg > 0.0 ? 100.0 * s.avg / loop_avg : 0.0;
        t.row({section_label(static_cast<ProfileCategory>(c)),
               report::fmt(s.min), report::fmt(s.avg), report::fmt(s.max),
               report::fmt(var, 1), report::fmt(pct, 1)});
    }
    t.row({"Loop", report::fmt(ranks->loop.min), report::fmt(loop_avg),
           report::fmt(ranks->loop.max), "", "100.0"});
    t.emit();

    // Load-balance line as a second one-row table. `ghost/owned` is the
    // halo width in atoms: it is what a slab-band or hop-count regression
    // moves, and it moves there long before it is visible in Comm seconds.
    report::Table lb("Load balance (atoms/rank)", {{"nlocal_min", 12},
                                                   {"nlocal_avg", 12},
                                                   {"nlocal_max", 12},
                                                   {"nghost_min", 12},
                                                   {"nghost_avg", 12},
                                                   {"nghost_max", 12},
                                                   {"ghost/owned", 12}});
    const double ratio =
        ranks->nlocal.avg > 0.0 ? ranks->nghost.avg / ranks->nlocal.avg : 0.0;
    lb.row(
        {report::fmt(ranks->nlocal.min, 0), report::fmt(ranks->nlocal.avg, 1),
         report::fmt(ranks->nlocal.max, 0), report::fmt(ranks->nghost.min, 0),
         report::fmt(ranks->nghost.avg, 1), report::fmt(ranks->nghost.max, 0),
         report::fmt(ratio, 2)});
    lb.emit();

    // Per component (bond vs angle vs dihedral vs pair vs pppm), so the
    // section rollup can be un-lumped; max over ranks.
    report::Table pc("Per-component [" + std::string(stage)
                         + "] (max-over-ranks s)",
                     {{"site", 30, report::Align::Left},
                      {"category", 10, report::Align::Left},
                      {"calls"},
                      {"max_s"}});
    // Scope sites: rank-local (an FFT-subgroup member times regions a
    // non-member never enters), so rank 0's values, not a collective.
    report::Table sc(
        "Scoped regions [" + std::string(stage) + "] (rank 0 s)",
        {{"site", 30, report::Align::Left}, {"calls"}, {"rank0_s"}});
    bool any_scope = false;
    for (std::size_t i = 0; i < reduced.size(); ++i) {
        const auto id = static_cast<SiteId>(i);
        const ProfileKey key = reduced.key(id);
        const ProfileStat& st = reduced.stat(id);
        if (reduced.is_scope(id)) {
            any_scope = true;
            sc.row({key.path(), std::to_string(st.calls),
                    report::fmt(st.total_s, 6)});
        } else {
            pc.row({key.path(), std::string(category_name(key.category)),
                    std::to_string(st.calls),
                    report::fmt(ranks->sites[i].max, 6)});
        }
    }
    pc.emit();
    if (any_scope)
        sc.emit();
}

// ── Memory breakdown ─────────────────────────────────────────────────────

std::size_t read_peak_rss_kb() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f)
        return 0;
    char line[256];
    std::size_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "VmHWM: %zu kB", &kb) == 1)
            break;
    }
    std::fclose(f);
    return kb;
}

namespace {
// MemReport::kNames index of a declared category {Atoms, Pair, Bonded, Neigh,
// Comm, Other}: reciprocal space counts as electrostatics (Pair).
std::size_t memory_bucket(ProfileCategory category) {
    switch (category) {
    case ProfileCategory::pair:
    case ProfileCategory::kspace:
        return 1;
    case ProfileCategory::bond:
        return 2;
    case ProfileCategory::neigh:
        return 3;
    case ProfileCategory::comm:
        return 4;
    default:
        return 5;
    }
}
} // namespace

MemReport reduce_memory(const ComponentMemory& local, std::size_t peak_rss_kb,
                        const Context& ctx) {
    MemReport rep;
    std::array<double, MemReport::kNumCat> cat{};
    for (std::size_t c = 0; c < local.by_category.size(); ++c)
        cat[memory_bucket(static_cast<ProfileCategory>(c))] +=
            static_cast<double>(local.by_category[c]);
    cat[0] += static_cast<double>(local.atoms);
    cat[4] += static_cast<double>(local.domain);

    double rss_mb = static_cast<double>(peak_rss_kb) / 1024.0;
    std::array<double, MemReport::kNumCat> csum = cat;
    double rss_min = rss_mb, rss_max = rss_mb, rss_sum = rss_mb;
    int ranks = 1;
#ifdef ATV_HAS_MPI
    if (const MPI_Comm comm = domain_comm(ctx); comm != MPI_COMM_NULL) {
        MPI_Comm_size(comm, &ranks);
        MPI_Allreduce(cat.data(), csum.data(), MemReport::kNumCat, MPI_DOUBLE,
                      MPI_SUM, comm);
        MPI_Allreduce(&rss_mb, &rss_min, 1, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(&rss_mb, &rss_max, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(&rss_mb, &rss_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    }
#else
    (void)ctx;
#endif
    rep.ranks = ranks;
    std::size_t acc = 0;
    for (int c = 0; c < MemReport::kNumCat; ++c) {
        rep.cat_bytes[static_cast<std::size_t>(c)] =
            static_cast<std::size_t>(csum[static_cast<std::size_t>(c)]);
        acc += rep.cat_bytes[static_cast<std::size_t>(c)];
    }
    rep.accounted_bytes = acc;
    rep.rss_sum_mb = rss_sum;
    rep.rss_min_mb = rss_min;
    rep.rss_avg_mb = rss_sum / ranks;
    rep.rss_max_mb = rss_max;
    return rep;
}

void emit_memory_table(const MemReport& rep, std::string_view stage) {
    const double gb = 1024.0 * 1024.0 * 1024.0;
    const double rss_sum_b = rep.rss_sum_mb * 1024.0 * 1024.0;
    const double acc = static_cast<double>(rep.accounted_bytes);
    // "Allocated" = the capacity AV's data structures requested; the % column
    // is share of that AV total (NOT of RSS — allocated capacity includes
    // reserved-but-untouched slack, so it can exceed resident RSS).
    report::Table t(
        "Memory breakdown [" + std::string(stage) + "]  ranks="
            + std::to_string(rep.ranks) + "  (AV-allocated, summed over ranks)",
        {{"Section", 14, report::Align::Left}, {"alloc(GB)"}, {"%AV"}});
    for (int c = 0; c < MemReport::kNumCat; ++c) {
        const double b =
            static_cast<double>(rep.cat_bytes[static_cast<std::size_t>(c)]);
        t.row({std::string(MemReport::kNames[static_cast<std::size_t>(c)]),
               report::fmt(b / gb, 3),
               report::fmt(acc > 0 ? 100.0 * b / acc : 0.0, 1)});
    }
    t.row({"AV total", report::fmt(acc / gb, 3), "100.0"});
    t.emit();

    // Resident footprint vs AV-allocated. When RSS > AV alloc, the remainder is
    // runtime / MPI library state / allocator overhead / libs (not AV data) —
    // the dominant term at high rank counts. When AV alloc > RSS, AV reserved
    // capacity it has not yet touched (lazy pages).
    report::Table pr("Peak RSS (resident) vs AV-allocated ["
                         + std::string(stage) + "]",
                     {{"metric", 18, report::Align::Left},
                      {"sum(GB)"},
                      {"per-rank avg(MB)"}});
    pr.row({"peak RSS (resident)", report::fmt(rss_sum_b / gb, 3),
            report::fmt(rep.rss_avg_mb, 1)});
    pr.row({"AV-allocated", report::fmt(acc / gb, 3),
            report::fmt(rep.ranks ? acc / gb * 1024.0 / rep.ranks : 0.0, 1)});
    const double delta = rss_sum_b - acc;
    pr.row({delta >= 0 ? "runtime/MPI/libs" : "AV reserved (untouched)",
            report::fmt((delta >= 0 ? delta : -delta) / gb, 3),
            report::fmt((delta >= 0 ? delta : -delta) / gb * 1024.0
                            / (rep.ranks ? rep.ranks : 1),
                        1)});
    pr.row({"RSS min/max (MB)",
            report::fmt(rep.rss_min_mb, 1) + " / "
                + report::fmt(rep.rss_max_mb, 1),
            ""});
    pr.emit();
}

} // namespace cpu
} // namespace ATV
