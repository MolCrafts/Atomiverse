/// @file cpu/semiempirical/dftb3_sampling.h
/// @brief Brillouin-zone sampling and neighbor requirements for DFTB3.
#pragma once

#include "atomiverse/cpu/semiempirical/dftb3_method.h"

namespace ATV::cpu::semiempirical
{

inline const DFTB3::Sampling& DFTB3::k_points() const { return sampling_; }

inline const cpu::NeighborConsumer* DFTB3::as_neighbor_consumer() const { return mesh_ ? this : nullptr; }

inline NeighborListMode DFTB3::neighbor_list_mode() const { return NeighborListMode::Full; }

inline units::Conversion DFTB3::cutoff_conversion(const units::UnitSystem& run) const
{
    return run.length_from_angstrom;
}

} // namespace ATV::cpu::semiempirical
