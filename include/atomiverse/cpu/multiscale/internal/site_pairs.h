/// @file cpu/multiscale/internal/site_pairs.h
/// @brief Physical site bonds from an owned half neighbor list.
#pragma once

#include <span>
#include <utility>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/vec3.h"

namespace ATV::cpu
{
class Frame;
struct PairList;

namespace multiscale::internal
{

struct SiteBond
{
    int i{}, j{}; ///< Indices in the fixed site order, i < j.
    Vec3 delta;   ///< Displacement from i to the listed image of j [Å].
};

/// @brief Resolve one complete, single-process frame. Instances own their scratch space.
class SitePairs
{
  public:
    /// @param tags Unique nonnegative atom tags in site order, 2 to 4096 entries.
    /// @param cutoff Strict interaction radius [Å].
    /// @param capacity Positive maximum number of interacting bonds.
    SitePairs(std::span<const TagInt> tags, double cutoff, int capacity);

    /// @param frame One owner per site, with any periodic images already shifted.
    ///              Periodic lengths must exceed twice the cutoff in an orthorhombic box.
    ///              Stored image shifts must agree with integer periods to within
    ///              1e-12 (float storage: 1024 machine epsilons) in both Å and turns.
    /// @param pairs Current owned half list. The provider guarantees complete coverage.
    /// @return Bonds in lexicographic order, valid until the next successful call.
    /// @throws std::invalid_argument On invalid input, duplicate bonds or insufficient capacity.
    [[nodiscard]] std::span<const SiteBond> resolve(const Frame& frame, const PairList& pairs);

  private:
    [[nodiscard]] int site(TagInt tag) const;
    void check_rows(const PairList& pairs, int total);

    double cutoff_;
    std::vector<std::pair<TagInt, int>> sites_;
    std::vector<int> owner_, row_site_;
    std::vector<std::pair<int, int>> ranges_;
    std::vector<SiteBond> bonds_, pending_;
};

} // namespace multiscale::internal
} // namespace ATV::cpu
