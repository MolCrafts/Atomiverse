/// @file cpu/device/chunked_range.h
/// @brief `cpu::device::ChunkedRange` — a thread-count-independent partition of
///        an index range, the unit of a **reproducible** OpenMP reduction.
///
/// Floating-point addition is not associative, so a sum split across threads depends on the split.
/// OpenMP's `reduction(+ : x)` and a merge of per-thread buffers leave the split to the runtime, and
/// the result varies with the thread count and from run to run.
///
/// A `ChunkedRange` cuts `[0, n)` into `chunks()` contiguous pieces whose boundaries depend on `n`
/// alone. Each chunk accumulates into its own slot, and the caller folds the slots in ascending chunk
/// order, so the schedule may stay `dynamic`.
///
/// ```cpp
/// const cpu::device::ChunkedRange r(ng, 64);
/// std::vector<double> part(static_cast<std::size_t>(r.chunks()), 0.0);
/// #pragma omp parallel for schedule(dynamic, 1)
/// for (long c = 0; c < r.chunks(); ++c) {
///     double s = 0.0;
///     for (long g = r.begin(c); g < r.end(c); ++g)
///         s += f(g);
///     part[static_cast<std::size_t>(c)] = s;
/// }
/// double total = 0.0;                      // fixed order, any thread count
/// for (double p : part)
///     total += p;
/// ```
///
/// The result is the fold of `chunks()` partial sums, not the sequential sum.
#pragma once

#include <algorithm>
#include <cstddef>

namespace ATV::cpu::device
{

/// @brief Chunk count for a reproducible reduction whose accumulator is a
///        *block* (a matrix, a grid) rather than a scalar.
///
/// A scalar reduction can afford as many chunks as it likes; a block reduction
/// pays `chunks x block_bytes` of accumulator. This caps the count so that
/// budget stays bounded, as a function of the **block size only** — putting the
/// thread count into it would hand the arithmetic straight back to the runtime,
/// which is the defect this whole header exists to remove.
///
/// @param block_bytes Size of one accumulator block [bytes].
/// @return Chunk count (dimensionless), in `[1, 64]`.
inline long block_reduce_chunks(std::size_t block_bytes)
{
    constexpr std::size_t kBudgetBytes = 64u << 20; // 64 MiB of accumulators
    constexpr long kMaxChunks = 64;
    if (block_bytes == 0)
        return kMaxChunks;
    return std::max<long>(1, std::min<long>(kMaxChunks, static_cast<long>(kBudgetBytes / block_bytes)));
}

/// @brief Fixed contiguous partition of `[0, n)` into at most `max_chunks`
///        pieces, independent of the OpenMP thread count.
///
/// Chunk `c` covers `[begin(c), end(c))`; the pieces are contiguous, disjoint,
/// and cover the whole range. Sizes differ by at most one element.
class ChunkedRange
{
  public:
    /// @brief Partition `[0, n)`.
    /// @param n Range length (dimensionless count); `n <= 0` yields zero chunks.
    /// @param max_chunks Upper bound on the number of pieces (dimensionless);
    ///        clamped to at least 1. Pick it well above the widest thread count
    ///        the range will run on so a dynamic schedule still balances, and
    ///        below whatever per-chunk accumulator memory the caller can hold.
    ChunkedRange(long n, long max_chunks)
        : n_(n > 0 ? n : 0), k_(n_ > 0 ? std::min(n_, std::max<long>(1, max_chunks)) : 0)
    {
    }

    /// @brief Number of chunks (dimensionless); 0 for an empty range.
    [[nodiscard]] long chunks() const { return k_; }

    /// @brief First index of chunk `c` (dimensionless), `0 <= c < chunks()`.
    [[nodiscard]] long begin(long c) const { return n_ * c / k_; }

    /// @brief One past the last index of chunk `c` (dimensionless).
    [[nodiscard]] long end(long c) const { return n_ * (c + 1) / k_; }

  private:
    long n_; ///< Range length.
    long k_; ///< Chunk count.
};

} // namespace ATV::cpu::device
