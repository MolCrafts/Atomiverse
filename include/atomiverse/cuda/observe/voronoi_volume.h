#pragma once
#include <vector>

namespace ATV::cpu
{
class Frame;
}
namespace ATV::cuda
{
/// @brief Periodic unweighted site volumes for a single snapshot.
class VoronoiVolume
{
  public:
    /// @brief Intersect image bisectors in double precision.
    /// @param frame Fully periodic orthorhombic snapshot in Å.
    /// @return Site volumes in Å³, in local row order.
    /// @throws std::invalid_argument For an empty, nonfinite or invalid snapshot.
    /// @throws std::runtime_error For coincidences or exhausted cell workspace.
    [[nodiscard]] std::vector<double> volumes(const cpu::Frame& frame) const;
};
} // namespace ATV::cuda
