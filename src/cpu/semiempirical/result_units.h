/// @file src/cpu/semiempirical/result_units.h
/// @brief Run units of the last results kept on a semiempirical method.
#pragma once

#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical::internal {

/// Energy units of the Frame per eV; one for a Frame without units.
double energy_per_ev(const Frame& frame);

/// Pressure units of the Frame per eV/Å³; one for a Frame without units.
double pressure_per_ev_a3(const Frame& frame);

} // namespace ATV::cpu::semiempirical::internal
