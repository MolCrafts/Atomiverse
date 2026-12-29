/// @file python/src/bindings/energy_result.h
/// @brief Python type of what `calc_energy` of every electronic-structure method returns.
#pragma once

#include <nanobind/nanobind.h>

#include "atomiverse/electronic/energy_result.h"

namespace nb = nanobind;

/// @brief Register `EnergyResult` on the module, unless another domain did.
/// @param m Extension module.
inline void bind_energy_result(nb::module_& m)
{
    using ATV::electronic::EnergyResult;
    if (nb::type<EnergyResult>().is_valid())
        return;
    nb::class_<EnergyResult>(m, "EnergyResult", "Total energy and convergence of one electronic-structure evaluation.")
        .def_ro("energy_ha", &EnergyResult::energy_ha,
                "Total energy [Hartree], the free energy with smeared occupations; "
                "frame.meta['energy'] holds the same value in Frame units.")
        .def_ro("converged", &EnergyResult::converged, "Whether the self-consistency loop met its thresholds.")
        .def_ro("iterations", &EnergyResult::iterations, "Self-consistency iterations; 0 for a method without a loop.");
}
