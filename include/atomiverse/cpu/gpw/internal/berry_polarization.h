/// @file cpu/gpw/internal/berry_polarization.h
/// @brief Ionic and occupied-orbital contributions to formal polarization.
#pragma once

#include "atomiverse/cpu/gpw/berry_polarization.h"

namespace ATV::cpu::gpw::internal
{
/// Set the ionic term and quantum of the neutral cell before solving.
void berry_ions(BerryPolarizationResult& out, const GpwParameters& method, const Frame& frame);

/// Evaluate one axis on a fixed occupied manifold ordered along mesh_dir.
void berry_direction(BerryPolarizationResult& out, const BerryPolarization& strings, int dir, int mesh_dir,
                     const GpwParameters& method, const GpwGeometry& geometry, const GpwResult& res);
} // namespace ATV::cpu::gpw::internal
