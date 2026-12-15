/// @file cpu/planewave/internal/upf_reader.h
/// @brief UPF parser admitting scalar norm-conserving data in atomic units.
#pragma once

#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include <string>

namespace ATV::cpu::pw::internal {

/// @brief Parse scalar NC positional v1 or XML UPF data.
/// @param path UPF file name.
/// @return Validated radial data with local potential and coupling in Ha.
NcPotentialData read_upf_v1(const std::string& path);

} // namespace ATV::cpu::pw::internal
