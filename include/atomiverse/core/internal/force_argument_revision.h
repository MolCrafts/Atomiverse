/// @file core/internal/force_argument_revision.h
#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace ATV::internal
{

/// Track host-side edits to a constant vector and its optional type selector.
/// A hash can lose simultaneous sign changes. Compare each argument exactly
/// and expose only the generation to the force and graph caches.
class ForceArgumentRevision
{
  public:
    ForceArgumentRevision() = default;
    ForceArgumentRevision(const ForceArgumentRevision&) = default;
    ForceArgumentRevision(ForceArgumentRevision&&) = default;
    ~ForceArgumentRevision() = default;

    // A borrowed fix keeps its cache identity across assignment. Compare the
    // incoming arguments with this object's last observation on the next run.
    ForceArgumentRevision& operator=(const ForceArgumentRevision& /*unused*/) noexcept { return *this; }
    ForceArgumentRevision& operator=(ForceArgumentRevision&& /*unused*/) noexcept { return *this; }

    std::uint64_t observe(double x, double y, double z, int type = 0) noexcept
    {
        const std::array bits{std::bit_cast<std::uint64_t>(x), std::bit_cast<std::uint64_t>(y),
                              std::bit_cast<std::uint64_t>(z)};
        if (generation_ == 0 || bits != bits_ || type != type_)
        {
            bits_ = bits;
            type_ = type;
            ++generation_;
        }
        return generation_;
    }

  private:
    std::array<std::uint64_t, 3> bits_{};
    std::uint64_t generation_ = 0;
    int type_ = 0;
};

} // namespace ATV::internal
