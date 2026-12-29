/// @file
/// @brief Exact angular quadrature lookup for grid selection and construction.
#pragma once

#include "atomiverse/cpu/scf/lebedev_data.h"
#include <span>

namespace ATV::cpu::scf::internal
{

/// Return the tabulated shell or throw if the requested point count is unavailable.
std::span<const lebedev::Point> lebedev_grid(int count);

} // namespace ATV::cpu::scf::internal
