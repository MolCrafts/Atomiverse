/// @file src/cpu/semiempirical/gfn1_halogen.h
/// @brief Directional halogen bonds in molecular GFN1, Grimme et al., JCTC 13, 1989 (2017).
#pragma once

#include "atomiverse/cpu/component/component.h"
#include "gfn1_geometry.h"

#include <span>

namespace ATV::cpu::semiempirical::internal
{
bool has_halogen_bonds(std::span<const int> numbers);
double halogen_bonds(const LaunchContext& ctx, const Gfn1System& sys, std::span<std::array<double, 3>> gradient);
} // namespace ATV::cpu::semiempirical::internal
