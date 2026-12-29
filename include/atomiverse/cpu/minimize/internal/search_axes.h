#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <cstddef>
#include <vector>

namespace ATV::cpu::minimizer::internal
{
/// Columns of the optional `fixed_axes` block: the atom tag, then one flag for each axis.
inline constexpr std::array<ColKey<int>, 4> axis_columns{{{"fixed_axes", "tag", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_x", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_y", kDynamicFieldId, ColDType::Int},
                                                          {"fixed_axes", "fixed_z", kDynamicFieldId, ColDType::Int}}};

/// One bit per locked component in xyz order. Empty storage lets unmasked
/// distributed runs follow changes to the local atom count.
class SearchAxes
{
  public:
    void build(const Frame& frame, bool migrating);
    [[nodiscard]] const unsigned char* data() const { return bits_.empty() ? nullptr : bits_.data(); }
    [[nodiscard]] int free_count(int n) const { return bits_.empty() ? 3 * n : free_; }
    [[nodiscard]] static std::array<double, 3> project(int bits, double x, double y, double z)
    {
        return {bits & 1 ? 0. : x, bits & 2 ? 0. : y, bits & 4 ? 0. : z};
    }
    void require_independent_wrapping(const Frame& frame) const;

  private:
    std::vector<unsigned char> bits_;
    int free_ = 0;
};

/// Coordinates (3 * row + axis) that neither atoms.fixed nor fixed_axes freezes.
std::vector<std::size_t> free_axes(const Frame& f);
} // namespace ATV::cpu::minimizer::internal
