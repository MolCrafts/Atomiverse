/// @file cpu/finite_element/internal/number_equations.h
/// @brief Free component indices shared by static equilibrium problems.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem::internal
{
/// Node-major equation numbers, with -1 on prescribed components.
std::vector<int> number_equations(const Frame& frame, std::span<const Unknown> unknowns);
} // namespace ATV::cpu::fem::internal
