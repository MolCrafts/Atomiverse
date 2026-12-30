/// @file cpu/finite_element/internal/heat_flux.h
/// @brief Consistent boundary loads for steady heat conduction.
#pragma once

#include <span>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem::internal
{

/// Add the prescribed inward flux integrated against each nodal shape function [W].
void add_heat_flux(const Frame& frame, const Element& element, std::span<double> load);

} // namespace ATV::cpu::fem::internal
