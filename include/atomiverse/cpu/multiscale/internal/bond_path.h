/// @file cpu/multiscale/internal/bond_path.h
/// @brief Radial crossings of prescribed piecewise linear site displacements.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

struct BondDrift
{
    int i{}, j{};    ///< Site indices in increasing order.
    Vec3 start, end; ///< Displacement from i to the same image of j at both endpoints [Å].
};

enum class CrossingKind
{
    simple,
    tangent,
    constant
};

struct BondEvent
{
    std::size_t bond;    ///< Index in the original bond span.
    double radius;       ///< Boundary radius [Å].
    double time, offset; ///< Normalized time in two parts. Difference the high and low parts separately.
    int change;          ///< Change in strict membership, +1 entering, -1 leaving, 0 otherwise.
    CrossingKind kind;   ///< A constant boundary contact is recorded once at time zero.
};

/// @brief Own a prescribed segment and its radial events in time, radius and bond order.
class BondPath
{
  public:
    /// @param count Number of sites in [2, 4096].
    /// @param bonds Complete candidate images sorted by (i, j). Hard interaction intervals may not overlap
    ///              for different images of the same pair. Each coordinate has magnitude at most 10000 Å.
    /// @param minimum Strict lower bound on separation along every segment [Å].
    /// @param inner Start of the switching interval [Å].
    /// @param cutoff Strict interaction radius [Å].
    /// @param list Neighbor radius [Å]. The four radii must increase in (0, 10000].
    /// @throws std::invalid_argument For invalid input, inconsistent endpoint membership or unresolved times.
    BondPath(int count, std::span<const BondDrift> bonds, double minimum, double inner, double cutoff, double list);

    [[nodiscard]] int sites() const { return sites_; }
    [[nodiscard]] double inner() const { return inner_; }
    [[nodiscard]] double cutoff() const { return cutoff_; }
    [[nodiscard]] std::span<const BondDrift> bonds() const { return bonds_; }
    [[nodiscard]] std::span<const BondEvent> events() const { return events_; }

  private:
    int sites_;
    double inner_, cutoff_;
    std::vector<BondDrift> bonds_;
    std::vector<BondEvent> events_;
};

} // namespace ATV::cpu::multiscale::internal
