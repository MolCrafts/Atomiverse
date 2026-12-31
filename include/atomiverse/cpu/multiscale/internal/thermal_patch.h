/// @file cpu/multiscale/internal/thermal_patch.h
/// @brief Equal-mass thermal contact atoms in stable tag order.
#pragma once

#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Migrating scalar membership on the atoms block (0 outside, 1 inside).
inline constexpr ColKey<int> kAtomThermal{"atoms", "thermal", kDynamicFieldId, ColDType::Int};

struct ThermalPatch
{
    std::vector<TagInt> tags;
    std::vector<int> rows;
    std::vector<Vec3> positions, velocities;
    double mass;
};

/// @brief Gather at least four thermal atoms without relying on a tag index.
/// @param frame Complete nonperiodic Frame with a migrating integer thermal column.
/// @return Members by increasing tag, with rows valid for this ordering of the Frame,
/// positions [length], velocities [length/time] and common mass [mass] in run units.
/// @throws std::invalid_argument For incomplete data, ambiguous tags or invalid members.
[[nodiscard]] ThermalPatch thermal_patch(const Frame& frame);

} // namespace ATV::cpu::multiscale::internal
