#pragma once

#include "atomiverse/cpu/semiempirical/gfn2_method.h"

namespace ATV::cpu::semiempirical
{

inline bool GFN2::provides_system_stress() const { return boundary_ == DftbBoundary::lattice; }
inline const NeighborConsumer* GFN2::as_neighbor_consumer() const { return provides_system_stress() ? this : nullptr; }
inline NeighborListMode GFN2::neighbor_list_mode() const { return NeighborListMode::Full; }

} // namespace ATV::cpu::semiempirical
