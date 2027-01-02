/// @brief Complete molecular neighbor rows in packed NDDO pair order.
#pragma once

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include <utility>

namespace ATV::cpu::semiempirical::internal
{
// The solver prepares complete molecular rows for each geometry. Direct and
// cached integral builds share the same packed order.

// A standalone integral block can also be evaluated directly on raw positions
// without a solver. Register a molecular list for those coordinates too.
class NddoPairs
{
  public:
    NddoPairs(const NDDOSystem& system, std::span<const int> retained)
        : NddoPairs(system, nullptr, nullptr, nullptr, retained)
    {
    }
    explicit NddoPairs(const NDDOSystem& system, const StorageReal* x = nullptr, const StorageReal* y = nullptr,
                       const StorageReal* z = nullptr, std::span<const int> retained = {});
    ~NddoPairs() = default;
    NddoPairs(const NddoPairs&) = delete;
    NddoPairs& operator=(const NddoPairs&) = delete;

    /// Transfer only the rows registered from raw positions. Frame layouts own their rows.
    [[nodiscard]] std::vector<int> take_local() && { return std::move(local_); }
    [[nodiscard]] std::size_t size() const { return rows_.size(); }
    [[nodiscard]] std::span<const int> lower(std::size_t i) const { return rows_.subspan(i * (i - 1) / 2, i); }

  private:
    std::vector<int> local_;
    std::span<const int> rows_;
};
} // namespace ATV::cpu::semiempirical::internal
