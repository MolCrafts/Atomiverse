/// @file cpu/record/profile_report.h
/// @brief Cross-rank reduction of an `ATV::Profile` over the driver's domain
///        communicator, and the LAMMPS-style end-of-run time and memory
///        tables rendered from it.
///
/// Machine output is the profile's JSON (`Profile::json()`); these tables
/// are the human summary. Output goes through the log module
/// (`core/report.h`), on rank 0.
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "atomiverse/core/profile.h"
#include "atomiverse/cpu/driver/runtime.h"

namespace ATV {
namespace cpu {

struct Context;

/// @brief Reduce a rank-local profile over the driver's domain communicator.
///
/// The domain communicator is the spatial decomposition's (`ctx.md.dd`);
/// without one (single rank, full replicas, a build without MPI) the
/// profile reduces over this rank alone. Collective over that communicator.
/// Component sites are reduced (per-site and per-category totals, loop wall,
/// owned/ghost rows: min / mean / max over ranks); scope sites stay
/// rank-local, as ranks may enter different scopes.
/// @param local This rank's profile.
/// @param ctx The run's context (communicator owner).
/// @return A copy of `local` carrying `Profile::Ranks`.
/// @throws std::runtime_error when the ranks registered different component
///         sites (every rank of one driver must build the same plan with
///         rank-independent component names).
Profile reduce_profile(const Profile& local, const Context& ctx);

/// @brief Emit the LAMMPS-style section table (one row per category, then
///        the loop), the load-balance line, the per-component table (max over
///        ranks) and the scope table (rank-0 values). The report logger
///        renders on rank 0 only.
/// @param reduced Output of `reduce_profile`.
/// @param stage Label of the run, e.g. "md".
void emit_profile_table(const Profile& reduced, std::string_view stage);

// ── Memory breakdown (built-in driver summary, peer of the timing table) ─────

/// @brief Process peak resident set size [kB] (Linux `/proc/self/status`
/// VmHWM). 0 if unavailable. The true high-water mark, not the current RSS.
std::size_t read_peak_rss_kb();

/// @brief Cross-rank-reduced memory breakdown for one run/stage. Each
/// `cat_bytes` entry is SUMMED across ranks (total footprint), while the
/// peak-RSS stats are per-rank min/avg/max + sum.
struct MemReport {
    static constexpr int kNumCat =
        6; ///< Atoms, Pair, Bonded, Neigh, Comm, Other
    static constexpr std::array<std::string_view, kNumCat> kNames{
        "Atoms", "Pair", "Bonded", "Neigh", "Comm", "Other"};
    std::array<std::size_t, kNumCat>
        cat_bytes{};                 ///< per-category, summed over ranks
    std::size_t accounted_bytes = 0; ///< Σ cat_bytes (AV-attributed resident)
    double rss_sum_mb = 0.0;         ///< Σ per-rank peak RSS
    double rss_min_mb = 0.0, rss_avg_mb = 0.0, rss_max_mb = 0.0;
    int ranks = 1;
};

/// @brief Reduce this rank's owned bytes (by declared category: pair and
/// kspace → Pair, bond → Bonded, neigh → Neigh, comm and the domain maps →
/// Comm, the rest → Other) and peak RSS over the domain communicator.
/// @param local This rank's bytes (`Runtime::collect_component_memory`).
/// @param peak_rss_kb This rank's peak RSS [kB].
/// @param ctx The run's context (communicator owner).
/// @return The reduced breakdown.
MemReport reduce_memory(const ComponentMemory& local, std::size_t peak_rss_kb,
                        const Context& ctx);

/// @brief Emit the human-readable memory table (console, rank 0): per-category
/// total + %RSS, the AV-accounted total, the unaccounted remainder
/// (runtime / MPI / allocator), and per-rank peak-RSS min/avg/max.
/// @param rep Output of `reduce_memory`.
/// @param stage Label of the run.
void emit_memory_table(const MemReport& rep, std::string_view stage);

} // namespace cpu
} // namespace ATV
