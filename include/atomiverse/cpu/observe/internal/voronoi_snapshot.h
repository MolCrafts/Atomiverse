#pragma once
namespace ATV::cpu {
class Frame;
namespace internal {
/// Validate the host snapshot shared by both tessellators.
void validate_voronoi_snapshot(const Frame& frame);
} // namespace internal
} // namespace ATV::cpu
