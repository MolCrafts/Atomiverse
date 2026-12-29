/// @file cpu/planewave/internal/upf_reader.h
/// @brief UPF parser admitting scalar norm-conserving data in atomic units.
#pragma once

#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include <string>

namespace ATV::cpu::pw::internal
{

/// @brief Parse scalar NC positional v1 or XML UPF data.
///
/// XML files may carry a nonlinear core correction (`core_correction="T"`
/// with `PP_NLCC`), read as a physical core density [e/Bohr³]; positional v1
/// files with a core correction, and augmentation, PAW and spin-orbit
/// channels in either format, are rejected.
/// @param path UPF file name.
/// @return Validated radial data with local potential and coupling in Ha.
NcPotentialData read_upf_v1(const std::string& path);
/// @brief Parse a scalar PBE UPF v2 with resolved PAW data.
NcPotentialData read_paw_upf(const std::string& path);

} // namespace ATV::cpu::pw::internal
