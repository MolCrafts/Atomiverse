#pragma once
namespace ATV::cpu
{
class Frame;
namespace internal
{
/// Validate the host snapshot shared by both tessellators.
void validate_voronoi_snapshot(const Frame& frame);
/// Size the periodic grid for a target spacing [Å], with at most one bin per site.
[[nodiscard]] int voronoi_bins(const Frame& frame, double spacing, int (&shape)[3]);
} // namespace internal
} // namespace ATV::cpu
